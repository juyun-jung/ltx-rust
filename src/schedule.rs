//! LTX-2.5 distilled sigma schedules (Stage 1 & Stage 2) and custom start-sigma rescaling.

pub const LTX_2_5_DISTILLED_SIGMAS: &[f32] = &[
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
];

pub const LTX_2_5_STAGE_2_DISTILLED_SIGMAS: &[f32] = &[0.85, 0.725, 0.4219, 0.0];

pub fn shorten_schedule(table: &[f32], steps: Option<usize>, keep_tail: bool) -> Vec<f32> {
    let n = table.len().saturating_sub(1);
    let Some(s) = steps else {
        return table.to_vec();
    };
    let s = s.clamp(1, n);
    if s == n {
        return table.to_vec();
    }
    if keep_tail {
        table[table.len() - (s + 1)..].to_vec()
    } else {
        let mut out = table[..s].to_vec();
        out.push(0.0);
        out
    }
}

pub fn rescale_stage2_sigmas(sigmas: &[f32], target_start: Option<f32>) -> Vec<f32> {
    let Some(t) = target_start else {
        return sigmas.to_vec();
    };
    if sigmas.is_empty() || sigmas[0] <= 0.0 {
        return sigmas.to_vec();
    }
    let scale = t / sigmas[0];
    sigmas
        .iter()
        .map(|&s| if s > 0.0 { s * scale } else { 0.0 })
        .collect()
}
