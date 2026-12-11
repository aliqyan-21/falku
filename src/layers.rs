use candle_core::{D, Result, Tensor};

// x: [n, dim]  w: [dim]
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (var + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(w)
}

// y = x @ w.T w: [out, in]
pub fn linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    x.matmul(&w.t()?)
}

// silu(x) = x / (1 + e^-x)
pub fn silu(x: &Tensor) -> Result<Tensor> {
    let denom = (x.neg()?.exp()? + 1.0)?;
    x / &denom
}

pub struct Mlp {
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    pub gate_mult: f64,
    pub down_mult: f64,
}

impl Mlp {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = silu(&(linear(x, &self.gate)? * self.gate_mult)?)?;
        let u = linear(x, &self.up)?;
        linear(&(u * g)?, &self.down)? * self.down_mult
    }
}
