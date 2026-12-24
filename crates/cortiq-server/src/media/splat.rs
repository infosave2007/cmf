//! A `.ply` of 3-D Gaussians as the page's viewer reads it: the common
//! `.splat` layout, 32 bytes a Gaussian: the place and the size as f32 × 3,
//! the colour with the opacity and the rotation (w, x, y, z) as u8 × 4.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

/// Degree-0 spherical harmonic.
const C0: f32 = 0.282_094_8;

fn odd(e: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
}

/// Write `to` from `from`; the number of Gaussians.
pub fn convert(from: &Path, to: &Path) -> std::io::Result<usize> {
    let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(from)?);
    let (n, names) = header(&mut r)?;
    let at = |name: &str| names.iter().position(|p| p == name).ok_or_else(|| odd(format!("the .ply has no {name}")));
    let three = |a: &str, b: &str, c: &str| -> std::io::Result<[usize; 3]> { Ok([at(a)?, at(b)?, at(c)?]) };
    let (place, colour, scale) =
        (three("x", "y", "z")?, three("f_dc_0", "f_dc_1", "f_dc_2")?, three("scale_0", "scale_1", "scale_2")?);
    let (opacity, turn) = (at("opacity")?, [at("rot_0")?, at("rot_1")?, at("rot_2")?, at("rot_3")?]);

    // The large and solid ones first, so that a part of the file is a whole object already.
    let mut rows: Vec<(f32, [u8; 32])> = Vec::with_capacity(n);
    let mut row = vec![0u8; names.len() * 4];
    for _ in 0..n {
        r.read_exact(&mut row)?;
        let v = |i: usize| f32::from_le_bytes([row[i * 4], row[i * 4 + 1], row[i * 4 + 2], row[i * 4 + 3]]);
        let mut out = [0u8; 32];
        let size = scale.map(|i| v(i).exp());
        for d in 0..3 {
            out[d * 4..d * 4 + 4].copy_from_slice(&v(place[d]).to_le_bytes());
            out[12 + d * 4..16 + d * 4].copy_from_slice(&size[d].to_le_bytes());
            out[24 + d] = ((0.5 + C0 * v(colour[d])) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        let solid = 1.0 / (1.0 + (-v(opacity)).exp());
        out[27] = (solid * 255.0).round() as u8;
        let q = turn.map(v);
        let len = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for (o, x) in out[28..].iter_mut().zip(q) {
            *o = (x / len * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8;
        }
        rows.push((solid * size[0] * size[1] * size[2], out));
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut w = std::io::BufWriter::new(std::fs::File::create(to)?);
    for (_, out) in &rows {
        w.write_all(out)?;
    }
    w.flush()?;
    Ok(n)
}

/// The number of vertices and the names of their values, all f32.
fn header(r: &mut impl BufRead) -> std::io::Result<(usize, Vec<String>)> {
    let (mut n, mut names, mut line) = (0usize, Vec::new(), String::new());
    for i in 0..1000 {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["ply"] if i == 0 => {}
            _ if i == 0 => return Err(odd("not a .ply file")),
            ["format", kind, _] if *kind != "binary_little_endian" => return Err(odd(format!("the .ply is {kind}"))),
            ["element", "vertex", count] => n = count.parse().map_err(odd)?,
            ["element", other, _] => return Err(odd(format!("the .ply holds {other}"))),
            ["property", "float", name] => names.push(name.to_string()),
            ["property", ..] => return Err(odd("the .ply has values that are not floats")),
            ["end_header"] => return Ok((n, names)),
            _ => {}
        }
    }
    Err(odd("the .ply has no end of its header"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gaussian_keeps_its_place_size_and_colour() {
        let dir = tempfile::tempdir().unwrap();
        let (ply, splat) = (dir.path().join("a.ply"), dir.path().join("a.splat"));
        let names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
        let mut b = b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n".to_vec();
        for n in names {
            b.extend_from_slice(format!("property float {n}\n").as_bytes());
        }
        b.extend_from_slice(b"end_header\n");
        let ln = |x: f32| x.ln();
        let small = [9.0, 9.0, 9.0, 0.0, 0.0, 0.0, 0.0, ln(0.1), ln(0.1), ln(0.1), 1.0, 0.0, 0.0, 0.0];
        let large = [1.0, 2.0, 3.0, 0.5 / C0, -0.5 / C0, 0.0, 20.0, ln(0.5), ln(0.25), ln(2.0), 0.0, 0.0, 3.0, 0.0];
        for v in small.iter().chain(&large) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&ply, b).unwrap();
        assert_eq!(convert(&ply, &splat).unwrap(), 2);
        let s = std::fs::read(&splat).unwrap();
        assert_eq!(s.len(), 64);
        let f = |i: usize| f32::from_le_bytes(s[i..i + 4].try_into().unwrap());
        assert_eq!([f(0), f(4), f(8)], [1.0, 2.0, 3.0], "the large one stands first");
        for (i, want) in [(12, 0.5), (16, 0.25), (20, 2.0)] {
            assert!((f(i) - want).abs() < 1e-5, "{}", f(i));
        }
        assert_eq!(s[24..28], [255, 0, 128, 255]);
        assert_eq!(s[28..32], [128, 128, 255, 128]);
        std::fs::write(&ply, b"plain text").unwrap();
        assert!(convert(&ply, &splat).is_err());
    }
}
