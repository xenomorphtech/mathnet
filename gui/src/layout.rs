//! Places cards in columns, data flowing left to right.
use eframe::egui::{Pos2, Rect, Vec2, pos2, vec2};

pub const CARD: Vec2 = vec2(210.0, 54.0);
pub const GAP: Vec2 = vec2(80.0, 20.0);

#[derive(Default)]
pub struct Layout {
    /// top left corner of each card
    pub at: Vec<Pos2>,
    /// the cards that use each card
    pub users: Vec<Vec<usize>>,
    /// the column of each card
    pub col: Vec<usize>,
}

impl Layout {
    /// `from` lists what each card is built from, always earlier cards.
    pub fn new(from: &[Vec<usize>]) -> Layout {
        let n = from.len();
        let mut users = vec![vec![]; n];
        // cards only depend on earlier ones, so one pass finds the longest path
        let mut col = vec![0usize; n];
        for i in 0..n {
            for &d in &from[i] {
                users[d].push(i);
                col[i] = col[i].max(col[d] + 1);
            }
        }
        // pull sources next to their first user, which shortens the edges
        for i in 0..n {
            if from[i].is_empty() {
                col[i] = users[i].iter().map(|&u| col[u] - 1).min().unwrap_or(0);
            }
        }
        let mut columns = vec![vec![]; col.iter().max().map_or(0, |m| m + 1)];
        for i in 0..n {
            columns[col[i]].push(i);
        }
        let mut at = vec![Pos2::ZERO; n];
        place(&mut at, &columns);
        // order rows by the average height of their neighbours
        for sweep in 0..8 {
            let links = if sweep % 2 == 0 { from } else { &users[..] };
            for c in &mut columns {
                let key = |&i: &usize| {
                    let l = &links[i];
                    if l.is_empty() { at[i].y } else { l.iter().map(|&j| at[j].y).sum::<f32>() / l.len() as f32 }
                };
                c.sort_by(|a, b| key(a).total_cmp(&key(b)));
            }
            place(&mut at, &columns);
        }
        Layout { at, users, col }
    }

    pub fn columns(&self) -> usize {
        self.col.iter().max().map_or(0, |m| m + 1)
    }

    pub fn card(&self, i: usize) -> Rect {
        Rect::from_min_size(self.at[i], CARD)
    }

    pub fn bounds(&self) -> Rect {
        (0..self.at.len()).fold(Rect::NOTHING, |r, i| r.union(self.card(i)))
    }
}

fn place(at: &mut [Pos2], columns: &[Vec<usize>]) {
    let step = CARD + GAP;
    for (k, c) in columns.iter().enumerate() {
        let top = -(c.len() as f32) * step.y / 2.0;
        for (row, &i) in c.iter().enumerate() {
            at[i] = pos2(k as f32 * step.x, top + row as f32 * step.y);
        }
    }
}
