//! Numbers and lists of booleans as rows of squares: full for 1, empty for 0.
use eframe::egui::*;
use mathnet::net::{Kind, Ty};

/// The bits of a number or a part of a list, highest first. `None` is undefined.
#[derive(Clone, PartialEq, Debug)]
pub struct Word {
    pub bits: Vec<Option<bool>>,
    pub negative: bool,
}

/// Numbers become a word each; a list of booleans becomes one number with element
/// 0 as the lowest bit, as in hex, 32 to a row; a matrix of them stays in place,
/// with a word for each row. `None` if there are fractions or undefined numbers.
pub fn words(v: &[f64], ty: Ty) -> Option<Vec<Word>> {
    let bit = |x: &f64| (!x.is_nan()).then_some(*x == 1.0);
    let word = |bits| Word { bits, negative: false };
    if ty.kind == Kind::Bool {
        return Some(if ty.cols == 1 {
            v.chunks(32).rev().map(|c| word(c.iter().rev().map(bit).collect())).collect()
        } else {
            v.chunks(ty.cols as usize).map(|c| word(c.iter().map(bit).collect())).collect()
        });
    }
    if !v.iter().all(crate::play::whole) {
        return None;
    }
    // the same width for all, so that they line up
    let top = v.iter().map(|x| x.abs() as u64).max().unwrap_or(0);
    let width = [8, 16, 32].into_iter().find(|w| top < 1 << w).unwrap_or(56);
    let bits = |x: u64| (0..width).rev().map(|i| Some(x >> i & 1 == 1)).collect();
    Some(v.iter().map(|x| Word { bits: bits(x.abs() as u64), negative: *x < 0.0 }).collect())
}

/// How many squares wide a word is, with a gap between bytes and room for a sign.
fn units(len: usize, sign: bool) -> f32 {
    len as f32 + ((len.max(1) - 1) / 8) as f32 * 0.5 + if sign { 1.0 } else { 0.0 }
}

fn widest(words: &[Word]) -> f32 {
    let sign = words.iter().any(|w| w.negative);
    units(words.iter().map(|w| w.bits.len()).max().unwrap_or(1), sign)
}

/// `right` is the top right corner, so that the lowest bits line up.
fn paint(p: &Painter, right: Pos2, w: &Word, s: f32, color: Color32) {
    let n = w.bits.len();
    for (i, b) in w.bits.iter().enumerate() {
        let low = n - 1 - i;
        let x = right.x - s * (low as f32 + 1.0 + (low / 8) as f32 * 0.5);
        let r = Rect::from_min_size(pos2(x, right.y), Vec2::splat(s)).shrink(s * 0.09);
        match b {
            Some(true) => _ = p.rect_filled(r, 0.0, color),
            // outlines of tiny squares would look full
            Some(false) if s < 5.0 => _ = p.rect_filled(r, 0.0, color.gamma_multiply(0.18)),
            Some(false) => _ = p.rect_stroke(r, 0.0, Stroke::new(1.0, color.gamma_multiply(0.45)), StrokeKind::Inside),
            None => _ = p.line_segment([r.left_bottom(), r.right_top()], Stroke::new(1.0, color)),
        }
    }
    if w.negative {
        let x = right.x - s * units(n, true);
        p.hline(x + 0.1 * s..=x + 0.8 * s, right.y + s / 2.0, Stroke::new((s / 6.0).max(1.0), color));
    }
}

/// Fill a box with as many words as can still be told apart.
pub fn paint_in(p: &Painter, area: Rect, words: &[Word], scale: f32, color: Color32) {
    let wide = widest(words);
    let mut n = words.len();
    let (mut size, mut per_row);
    loop {
        // the arrangement with the largest squares
        (size, per_row) = (1..=n).map(|k| {
            let across = area.width() / (k as f32 * (wide + 1.0) - 1.0);
            (across.min(area.height() / (n.div_ceil(k) as f32 * 1.3)), k)
        }).fold((0.0, 1), |a, b| if b.0 > a.0 { b } else { a });
        if size >= 1.4 * scale || n <= 1 {
            break;
        }
        n = n.div_ceil(2);
    }
    size = size.min(9.0 * scale);
    for (i, w) in words[..n].iter().enumerate() {
        let (row, k) = ((i / per_row) as f32, (i % per_row) as f32);
        let right = area.min + vec2((k * (wide + 1.0) + wide) * size, row * 1.3 * size);
        paint(p, right, w, size, color);
    }
    if n < words.len() {
        p.text(area.right_bottom(), Align2::RIGHT_BOTTOM, "…", FontId::proportional(10.0 * scale), color);
    }
}

/// The size for squares, so that `across` words fit next to each other.
pub fn size(words: &[Word], across: usize, width: f32) -> f32 {
    ((width - 12.0 * across as f32) / (across as f32 * widest(words))).clamp(4.5, 10.0)
}

/// One word of several, all with the same space.
pub fn show(ui: &mut Ui, words: &[Word], i: usize, s: f32, color: Color32) -> Response {
    let (r, resp) = ui.allocate_exact_size(vec2(widest(words) * s, s + 4.0), Sense::hover());
    if ui.is_rect_visible(r) {
        paint(ui.painter(), r.right_top() + vec2(0.0, 2.0), &words[i], s, color);
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_of_values() {
        let real = |n| Ty::new(Kind::Real, n, 1).unwrap();
        let text = |v: &[f64], ty| {
            let w = words(v, ty)?;
            let one = |w: &Word| w.bits.iter().map(|b| b.map_or('?', |b| if b { '1' } else { '0' })).collect::<String>();
            Some(w.iter().map(|w| if w.negative { "-" } else { "" }.to_string() + &one(w)).collect::<Vec<_>>())
        };
        assert_eq!(text(&[5.0, -2.0], real(2)).unwrap(), ["00000101", "-00000010"]);
        assert_eq!(text(&[3735928559.0], real(1)).unwrap(), [format!("{:032b}", 0xdeadbeefu32)]);
        assert_eq!(text(&[9007199254740992.0], real(1)).unwrap(), [format!("{:056b}", 1u64 << 53)]);
        assert_eq!((text(&[0.5], real(1)), text(&[f64::NAN], real(1))), (None, None));
        // element 0 is the lowest bit, but matrices stay in place
        let mut v = vec![0.0; 34];
        (v[0], v[1], v[33]) = (1.0, f64::NAN, 1.0);
        let list = text(&v, Ty::new(Kind::Bool, 34, 1).unwrap()).unwrap();
        assert_eq!((list[0].as_str(), &list[1][29..]), ("10", "0?1"));
        assert_eq!(text(&[1.0, 0.0, 0.0, 0.0, 1.0, 1.0], Ty::new(Kind::Bool, 2, 3).unwrap()).unwrap(), ["100", "011"]);
    }
}
