//! An append-only network of formulas, shared by many agents.
//!
//! * `net`    - ECS-style storage: entities are indices, components are columns
//! * `parse`  - the text language agents write
//! * `eval`   - batched, deterministic, multi-threaded sampling
//! * `cache`  - samples already drawn, by the content of the formula
//! * `verify` - statistical contracts
//! * `store`  - the shared log: proposals, proven commits, tests
//! * `search` - finds the value of a formula that meets or optimizes a claim
//! * `render` - SVG view of part of the network
pub mod cache;
mod disk;
pub mod eval;
pub mod net;
pub mod parse;
pub mod render;
pub mod search;
mod special;
pub mod store;
pub mod verify;
mod vmath;

#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);
pub type Result<T> = std::result::Result<T, Error>;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(format!("io: {e}"))
    }
}

/// The standard library, written in the formula language.
pub const STD: &str = include_str!("std.mn");

pub fn err<T>(m: impl Into<String>) -> Result<T> {
    Err(Error(m.into()))
}
