"""SGFDecode: fixed-buffer decode state over an SGFField (frame_update="absorb").

Same cache interface as SGFField (begin / attend / end), so NBModel.forward drives it unchanged. Keys are rotated only
when the structure changes (a fifo token is written, an absorb happens, the static frame mode switches), not on every
forward. Logits equal SGFField(frame_update="absorb") step for step (tests/test_decode.py).

Layout per cache layer cl (device field.devs[cl]):
  static group   Ks, Vs [nkv, A+G, d]; bs [nkv, A+G] fp32. Slots 0..A-1 anchor, A..A+n-1 wells, rest dead (bias -1e9).
  dynamic group  Kd, Vd [nkv, r+Wcap, d]. Recalled slot j at relative position j-r; fifo slot i at r+i, position i.
  Fk [nkv, Wcap, d]  pre-RoPE fifo keys, handed back to the field at absorb.
Relative positions: the dynamic group is rotated relative to base = seen - f (true position of fifo slot 0). The static
group is rotated relative to base in identity mode and in the frame in frame mode. Both groups use their own query
rotation (see attend). Wcap = W + B + t_max; buffers grow if a forward or rollback-less commit needs more.
"""
from __future__ import annotations

import math

import torch

from sgf.caches import SGFField, _grow, rope

NEG_DEAD = -1.0e9  # bias of unused static slots (finite, avoids NaN)


class SGFDecode:
    def __init__(self, field: SGFField, t_max: int = 8, auto_absorb: bool = True):
        assert field.frame_update == "absorb", "SGFDecode needs SGFField(frame_update='absorb')"
        assert field.a == field.A, "anchor must be full before SGFDecode takes over"
        self.field = field
        self.cfg = field.cfg
        self.theta = field.theta
        self.dtype = field.dtype
        self.devs = field.devs
        self.ncl = self.cfg.n_cache_layers
        self.nkv, self.nh, self.d = self.cfg.n_kv, self.cfg.n_heads, self.cfg.head_dim
        self.A, self.G, self.W, self.B, self.S = field.A, field.G, field.W, field.B, field.S
        self.t_max = t_max
        self.auto_absorb = auto_absorb
        self.r = int(field.r)
        self.seen = int(field.seen)
        self.f = int(field.f)
        self.ids_list = [int(t) for t in field.fids.tolist()]
        assert len(self.ids_list) == self.f
        if self.f:
            want = torch.arange(self.seen - self.f, self.seen, dtype=torch.float32)
            assert torch.equal(field.fpos[: self.f].float(), want), "fifo positions must be contiguous"
        self.T = 0
        self._pending = []
        self.frame = False
        self.static_frame = None
        self.static_dirty = True
        A, G, r, d, nkv = self.A, self.G, self.r, self.d, self.nkv
        Wcap = self.W + self.B + t_max
        self.Ks, self.Vs, self.bs, self.Kd, self.Vd, self.Fk = [], [], [], [], [], []
        for cl in range(self.ncl):
            dev = self.devs[cl]
            self.Ks.append(torch.zeros(nkv, A + G, d, dtype=self.dtype, device=dev))
            self.Vs.append(torch.zeros_like(self.Ks[-1]))
            self.bs.append(torch.full((nkv, A + G), NEG_DEAD, dtype=torch.float32, device=dev))
            kd = torch.zeros(nkv, r + Wcap, d, dtype=self.dtype, device=dev)
            vd = torch.zeros_like(kd)
            if r:
                kd[:, :r] = rope(field.rk[cl], torch.arange(-r, 0, dtype=torch.float32, device=dev), self.theta)
                vd[:, :r] = field.rv[cl]
            self.Kd.append(kd)
            self.Vd.append(vd)
            self.Fk.append(torch.zeros(nkv, Wcap, d, dtype=self.dtype, device=dev))
        self._load_fifo()

    # host state ----------------------------------------------------------------------------------------------------
    @property
    def base(self) -> int:
        """True position of fifo slot 0 (= seen when the fifo is empty). Constant between absorbs."""
        return self.seen - self.f

    # fifo / buffers ------------------------------------------------------------------------------------------------
    def _ensure(self, nf: int) -> None:
        for cl in range(self.ncl):
            self.Kd[cl] = _grow(self.Kd[cl], self.r + nf, 1)
            self.Vd[cl] = _grow(self.Vd[cl], self.r + nf, 1)
            self.Fk[cl] = _grow(self.Fk[cl], nf, 1)

    def _load_fifo(self) -> None:
        """Copy the field's fifo (pre-RoPE keys, values) into the buffers and rotate the keys to fifo positions."""
        f, r, fld = self.f, self.r, self.field
        if not f:
            return
        for cl in range(self.ncl):
            dev = self.devs[cl]
            self.Fk[cl][:, :f] = fld.fk[cl][:, :f]
            self.Vd[cl][:, r:r + f] = fld.fv[cl][:, :f]
            self.Kd[cl][:, r:r + f] = rope(self.Fk[cl][:, :f], torch.arange(f, dtype=torch.float32, device=dev),
                                           self.theta)

    def _rebuild_static(self, frame: bool) -> None:
        """Rotate anchor and wells for the mode the coming forward needs (identity: relative to base; frame: the
        field's frame positions, wells from the field's cached _wells_pos)."""
        fld, A, base, n = self.field, self.A, self.base, self.field.n
        for cl in range(self.ncl):
            dev = self.devs[cl]
            anc = torch.arange(A, dtype=torch.float32, device=dev)
            self.Ks[cl][:, :A] = rope(fld.ak[cl][:, :A], anc if frame else anc - base, self.theta)
            self.Vs[cl][:, :A] = fld.av[cl][:, :A]
            self.bs[cl][:, :A] = 0.0
            if n:
                wpos = fld._wells_pos(cl) if frame else fld.wp[cl][:, :n] - base
                self.Ks[cl][:, A:A + n] = rope(fld.wk[cl][:, :n].to(self.dtype), wpos.to(dev), self.theta)
                self.Vs[cl][:, A:A + n] = fld.wv[cl][:, :n].to(self.dtype)
                if fld.mass_bias:
                    self.bs[cl][:, A:A + n] = fld._compute_well_bias([cl])[0]
                else:
                    self.bs[cl][:, A:A + n] = 0.0
            self.bs[cl][:, A + n:] = NEG_DEAD

    def _dyn_mask(self, dev) -> torch.Tensor:
        """[T, r+f0+T] float mask: recalled always visible; fifo slot i visible to new token j iff i <= f0+j."""
        T, f0, r = self.T, self.f, self.r
        Nd = r + f0 + T
        idx = torch.arange(Nd, device=dev)
        jj = torch.arange(T, device=dev)
        vis = (idx[None, :] < r) | ((idx[None, :] - r) <= (f0 + jj)[:, None])
        return torch.zeros(T, Nd, device=dev).masked_fill(~vis, float("-inf"))

    # per forward ---------------------------------------------------------------------------------------------------
    def begin(self, ids: torch.Tensor) -> None:
        T = int(ids.shape[0])
        self.T = T
        self._pending = [int(t) for t in ids.reshape(-1).tolist()]
        fld = self.field
        fld.seen, fld.T = self.seen, T           # the field's frame helpers (_wells_pos, _frame) read these
        frame = self.seen + T > self.A + self.S  # same rule as SGFField._frame()
        if self.static_dirty or frame != self.static_frame:
            self._rebuild_static(frame)
            self.static_frame, self.static_dirty = frame, False
        self.frame = frame
        f0 = self.f
        self._pos_new = torch.arange(f0, f0 + T, dtype=torch.float32)
        if frame:
            self._pos_stat = float(self.A + self.S) - (T - 1 - torch.arange(T, dtype=torch.float32))
        else:
            self._pos_stat = self._pos_new
        self._ensure(f0 + T)

    @torch.no_grad()
    def attend(self, cl, q, k, v):
        T, f0, r = self.T, self.f, self.r
        dev = self.devs[cl]
        nkv, nh, d = self.nkv, self.nh, self.d
        rep = nh // nkv
        kt = k.transpose(0, 1).to(dev)                 # [nkv, T, d] pre-RoPE
        vt = v.transpose(0, 1).to(dev)
        qt = q.transpose(0, 1).to(dev)                 # [nh, T, d] pre-RoPE
        pos_new = self._pos_new.to(dev)
        self.Fk[cl][:, f0:f0 + T] = kt
        self.Kd[cl][:, r + f0:r + f0 + T] = rope(kt, pos_new, self.theta)
        self.Vd[cl][:, r + f0:r + f0 + T] = vt
        Nd = r + f0 + T
        scale = 1.0 / math.sqrt(d)
        qd = rope(qt, pos_new, self.theta).float().reshape(nkv, rep, T, d)
        qs = rope(qt, self._pos_stat.to(dev), self.theta).float().reshape(nkv, rep, T, d)
        s_st = torch.einsum("grtd,gnd->grtn", qs, self.Ks[cl].float()) * scale
        s_st = s_st + self.bs[cl][:, None, None, :]
        s_dy = torch.einsum("grtd,gnd->grtn", qd, self.Kd[cl][:, :Nd].float()) * scale
        s_dy = s_dy + self._dyn_mask(dev)[None, None]
        w = torch.softmax(torch.cat([s_st, s_dy], dim=-1), dim=-1)
        Ns = s_st.shape[-1]
        out = torch.einsum("grtn,gnd->grtd", w[..., :Ns], self.Vs[cl].float())
        out = out + torch.einsum("grtn,gnd->grtd", w[..., Ns:], self.Vd[cl][:, :Nd].float())
        return out.reshape(nh, T, d).transpose(0, 1).reshape(T, nh * d).to(self.dtype)

    def end(self) -> None:
        T = self.T
        self.ids_list.extend(self._pending)
        self._pending = []
        self.seen += T
        self.f += T
        if self.auto_absorb:
            self.commit()

    # commit / absorb / rollback ------------------------------------------------------------------------------------
    def commit(self) -> None:
        """Run the absorb check (SGFField.end does this when auto_absorb is on)."""
        if self.f - self.W >= self.B:
            self._absorb()

    def rollback(self, n: int) -> None:
        """Remove the last n tokens. Only valid if no absorb happened since they were added."""
        assert n >= 0 and self.f - n >= 0, "rollback past the fifo (an absorb already happened)"
        self.f -= n
        self.seen -= n
        if n:
            self.ids_list = self.ids_list[:-n]

    def _absorb(self) -> None:
        fld, f, r = self.field, self.f, self.r
        m = f - self.W
        base = self.base
        for cl in range(self.ncl):
            fld.fk[cl] = _grow(fld.fk[cl], f, 1)
            fld.fv[cl] = _grow(fld.fv[cl], f, 1)
            fld.fk[cl][:, :f] = self.Fk[cl][:, :f]
            fld.fv[cl][:, :f] = self.Vd[cl][:, r:r + f]
        fld.f = f
        fld.fpos = torch.arange(base, base + f, dtype=torch.float32)
        fld.fids = torch.tensor(self.ids_list, dtype=torch.long)
        fld.seen = self.seen
        fld._absorb(m)                                  # drops sinks, appends wells, merges, clears _wpos cache
        self.f = int(fld.f)
        self.ids_list = self.ids_list[m:]
        assert self.f == self.W and [int(t) for t in fld.fids.tolist()] == self.ids_list
        self._load_fifo()
        self.static_dirty = True                         # wells / bias / anchor-relative positions changed

    def stats(self):
        return {"tokens_seen": self.seen, "fifo": self.f, "recalled": self.r, "frame": self.frame,
                "wells": self.field.n, "base": self.base}
