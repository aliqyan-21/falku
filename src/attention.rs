use crate::layers::linear;
use candle_core::{D, Device, Result, Tensor};

// cos and sin table
pub fn rope_tables(n: usize, hd: usize, theta: f64, dev: &Device) -> Result<(Tensor, Tensor)> {
    let half: usize = hd / 2;
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    for pos in 0..n {
        for i in 0..half {
            let inv_freq = theta.powf(-(2.0 * i as f64) / hd as f64);
            let angle = pos as f64 * inv_freq;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    let a = Tensor::from_vec(cos, (n, half), dev)?;
    let b = Tensor::from_vec(sin, (n, half), dev)?;
    Ok((a, b))
}

// x: [heads, n, hd]
// split last axis in two halves and rotate
pub fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half: usize = x.dim(D::Minus1)? / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    let a = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let b = (x2.broadcast_mul(cos)? + x1.broadcast_mul(sin)?)?;
    Tensor::cat(&[&a, &b], D::Minus1)
}

// ...softmax
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    let max = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&max)?.exp()?;
    let sum = e.sum_keepdim(D::Minus1)?;
    e.broadcast_div(&sum)
}

pub struct Attention {
    pub q: Tensor, // Q
    pub k: Tensor, // K
    pub v: Tensor, // V
    pub o: Tensor, // output
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub key_mult: f64,
    pub rope_theta: f64,
}

impl Attention {
    // x: [n, 1024] -> [n, 1024]
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (n, _) = x.dims2()?; // todo: try dims()
        let (nh, nkv, hd) = (self.n_heads, self.n_kv_heads, self.head_dim);

        // project, split into heads (same mech different tensors)
        let q = linear(x, &self.q)?
            .reshape((n, nh, hd))?
            .transpose(0, 1)?
            .contiguous()?;
        let k = (linear(x, &self.k)? * self.key_mult)?
            .reshape((n, nkv, hd))?
            .transpose(0, 1)?
            .contiguous()?;
        let v = linear(x, &self.v)?
            .reshape((n, nkv, hd))?
            .transpose(0, 1)?
            .contiguous()?;

        // rotate q and k (not v)
        let dev = x.device();
        let (cos, sin) = rope_tables(n, hd, self.rope_theta, dev)?;
        let q = apply_rope(&q, &cos, &sin)?;
        let k = apply_rope(&k, &cos, &sin)?;

        // GQA
        // repeate kv head until we have nh of them
        let rep = nh / nkv;
        let expand = |t: Tensor| -> candle_core::Result<Tensor> {
            t.unsqueeze(1)?
                .broadcast_as((nkv, rep, n, hd))?
                .contiguous()?
                .reshape((nh, n, hd))
        };
        let (k, v) = (expand(k)?, expand(v)?);

        // scores: [nh, n, n]
        let scale = 1.0 / (hd as f64).sqrt();
        let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * scale)?;

        // casual mask (i>j => -inf)
        let mut m = vec![0f32; n * n];
        for r in 0..n {
            for c in (r + 1)..n {
                m[r * n + c] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(m, (n, n), dev)?;
        let probs = softmax(&scores.broadcast_add(&mask)?)?;

        let out = probs
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, nh * hd))?;
        linear(&out, &self.o)
    }
}
