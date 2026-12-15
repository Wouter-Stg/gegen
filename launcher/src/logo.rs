//! Gegen's logo (web/public/favicon.svg) drawn in code: for the window, the taskbar and the shortcuts' .ico.

/// The logo as RGBA pixels, n x n, 4x4 supersampled.
pub fn rgba(n: u32) -> Vec<u8> {
    let s = 32.0 / n as f32; // logo units per pixel
    let mut px = Vec::with_capacity((n * n * 4) as usize);
    for y in 0..n {
        for x in 0..n {
            let (mut r, mut g, mut b, mut a) = (0.0f32, 0.0, 0.0, 0.0);
            for sy in 0..4 {
                for sx in 0..4 {
                    let (u, v) = ((x as f32 + (sx as f32 + 0.5) / 4.0) * s, (y as f32 + (sy as f32 + 0.5) / 4.0) * s);
                    if let Some([cr, cg, cb]) = colour_at(u, v) {
                        r += cr;
                        g += cg;
                        b += cb;
                        a += 1.0;
                    }
                }
            }
            if a > 0.0 {
                px.extend([(r / a) as u8, (g / a) as u8, (b / a) as u8, (a / 16.0 * 255.0) as u8]);
            } else {
                px.extend([0, 0, 0, 0]);
            }
        }
    }
    px
}

fn colour_at(u: f32, v: f32) -> Option<[f32; 3]> {
    if !in_rounded_rect(u, v, 1.5, 1.5, 29.0, 29.0, 7.0) {
        return None;
    }
    let white = [(19.0, 16.0, 3.4), (10.0, 8.5, 2.4), (7.5, 16.0, 2.4), (10.0, 23.5, 2.4)]
        .iter()
        .any(|&(cx, cy, r)| (u - cx).powi(2) + (v - cy).powi(2) <= r * r)
        || [((13.0, 10.5), (15.8, 13.0)), ((11.0, 16.0), (14.8, 16.0)), ((13.0, 21.5), (15.8, 19.0))]
            .iter()
            .any(|&(a, b)| seg_dist(u, v, a, b) <= 0.9);
    Some(if white { [255.0; 3] } else { [208.0, 59.0, 59.0] })
}

fn in_rounded_rect(u: f32, v: f32, x: f32, y: f32, w: f32, h: f32, r: f32) -> bool {
    let (cx, cy) = (u.clamp(x + r, x + w - r), v.clamp(y + r, y + h - r));
    u >= x && u <= x + w && v >= y && v <= y + h && (u - cx).powi(2) + (v - cy).powi(2) <= r * r
}

fn seg_dist(u: f32, v: f32, (ax, ay): (f32, f32), (bx, by): (f32, f32)) -> f32 {
    let (dx, dy) = (bx - ax, by - ay);
    let t = (((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
    ((u - ax - t * dx).powi(2) + (v - ay - t * dy).powi(2)).sqrt()
}

/// A Windows .ico (16, 32, 48 and 256 px, 32-bit bitmaps) for the shortcuts and Apps & features.
pub fn ico() -> Vec<u8> {
    let sizes = [16u32, 32, 48, 256];
    let images: Vec<Vec<u8>> = sizes.iter().map(|&n| bmp(n)).collect();
    let mut out = vec![0, 0, 1, 0, sizes.len() as u8, 0];
    let mut offset = 6 + 16 * sizes.len() as u32;
    for (&n, img) in sizes.iter().zip(&images) {
        let d = if n >= 256 { 0 } else { n as u8 };
        out.extend([d, d, 0, 0, 1, 0, 32, 0]);
        out.extend((img.len() as u32).to_le_bytes());
        out.extend(offset.to_le_bytes());
        offset += img.len() as u32;
    }
    for img in images {
        out.extend(img);
    }
    out
}

/// One icon image: BITMAPINFOHEADER (height doubled for the mask), BGRA rows bottom-up, then an empty AND mask.
fn bmp(n: u32) -> Vec<u8> {
    let px = rgba(n);
    let mut out = Vec::new();
    for v in [40u32, n, n * 2] {
        out.extend(v.to_le_bytes());
    }
    out.extend(1u16.to_le_bytes());
    out.extend(32u16.to_le_bytes());
    out.extend([0u8; 24]);
    for y in (0..n).rev() {
        for x in 0..n {
            let i = ((y * n + x) * 4) as usize;
            out.extend([px[i + 2], px[i + 1], px[i], px[i + 3]]);
        }
    }
    let mask_row = n.div_ceil(32) * 4;
    out.extend(vec![0u8; (mask_row * n) as usize]);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn logo_has_red_and_white_and_corners_are_clear() {
        let px = super::rgba(32);
        assert_eq!(px[3], 0); // top-left corner is outside the rounded square
        let at = |x: usize, y: usize| &px[(y * 32 + x) * 4..(y * 32 + x) * 4 + 4];
        assert_eq!(at(19, 16), [255, 255, 255, 255]); // the big dot
        assert_eq!(at(26, 26)[0], 208); // red background
        let ico = super::ico();
        assert_eq!(&ico[..6], &[0, 0, 1, 0, 4, 0]);
    }
}
