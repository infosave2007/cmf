//! A shard file is mapped, not read (5.12.2026: a 37 GB mix on a 31 GB machine): the mapped ids equal the read ones,
//! truncation and clones see the same ids, and a mix of mapped shards splits its held-out tail as before.
use cortiq_embryo::train::{Mix, Shard, Tokens};

#[test]
fn mapped_shard_equals_the_read_one() {
    let dir = std::env::temp_dir().join(format!("shard_map_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ids: Vec<u16> = (0..50_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as u16).collect();
    let path = dir.join("a.u16");
    Shard { tokens: ids.clone().into() }.save(&path).unwrap();
    let mapped = Shard::load(&path).unwrap();
    assert!(matches!(mapped.tokens, Tokens::Mapped { .. }), "a .u16 file is mapped by default");
    assert_eq!(&mapped.tokens[..], &ids[..]);
    let mut t = mapped.tokens.clone();
    t.truncate(1234);
    assert_eq!(&t[..], &ids[..1234]);
    assert_eq!(mapped.tokens.len(), ids.len(), "truncating a clone leaves the original whole");
    let (mix, val) = Mix::load(&[format!("{}:1", path.display())], 0.0, 64).unwrap();
    let cut = ids.len() - 66;
    assert_eq!(&mix.shards[0].tokens[..], &ids[..cut]);
    assert_eq!(&val.tokens[..], &ids[cut..]);
    std::fs::remove_dir_all(&dir).unwrap();
}
