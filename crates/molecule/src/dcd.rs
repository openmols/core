//! DCD trajectories (CHARMM/NAMD layout, as OpenMM, mdtraj and MDAnalysis
//! write them): coordinates in ångström, one frame after another, read into
//! [`Structure::frames`](crate::Structure) on a topology from a PDB.
//!
//! Layout: Fortran unformatted records, each framed by its byte length. The
//! header holds `CORD` and 20 control integers (frame count, fixed atoms,
//! whether frames carry a unit cell), then a title record and the atom count.
//! Each frame is an optional 48-byte unit cell, then X, Y and Z as `f32`.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;

/// Which frames to read, so a long trajectory fits in memory.
#[derive(Clone, Copy, Debug)]
pub struct Selection {
    /// Read every `stride`-th frame (1 = all).
    pub stride: usize,
    /// Stop after this many frames have been kept.
    pub max_frames: usize,
}

impl Default for Selection {
    fn default() -> Self {
        Self { stride: 1, max_frames: 5_000 }
    }
}

#[derive(Debug)]
pub struct Header {
    pub atoms: usize,
    /// Frames in the file (from its size, which outlasts a stale header count).
    pub frames: usize,
    pub unit_cell: bool,
}

struct Reader<R> {
    inner: R,
    big_endian: bool,
}

impl<R: Read + Seek> Reader<R> {
    fn i32(&mut self) -> Result<i32> {
        let mut b = [0u8; 4];
        self.inner.read_exact(&mut b)?;
        Ok(if self.big_endian { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) })
    }

    /// One record's bytes, checking the length markers on both sides.
    fn record(&mut self) -> Result<Vec<u8>> {
        let len = self.i32()?;
        ensure!(len >= 0, "corrupt record length {len}");
        let mut data = vec![0u8; len as usize];
        self.inner.read_exact(&mut data)?;
        let end = self.i32()?;
        ensure!(end == len, "record markers disagree ({len} and {end}): not a 32-bit DCD, or the file is damaged");
        Ok(data)
    }

    fn skip_record(&mut self, expected: usize) -> Result<()> {
        let len = self.i32()?;
        ensure!(len as usize == expected, "expected a {expected}-byte record, found {len}");
        self.inner.seek(SeekFrom::Current(len as i64 + 4))?;
        Ok(())
    }

    fn floats(&mut self, n: usize) -> Result<Vec<f32>> {
        let data = self.record()?;
        ensure!(data.len() == n * 4, "a coordinate record holds {} values, not the {n} atoms of the header", data.len() / 4);
        Ok(data
            .chunks_exact(4)
            .map(|c| {
                let b = [c[0], c[1], c[2], c[3]];
                if self.big_endian { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) }
            })
            .collect())
    }
}

fn int_at(data: &[u8], i: usize, big_endian: bool) -> i32 {
    let b = [data[i], data[i + 1], data[i + 2], data[i + 3]];
    if big_endian { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) }
}

fn open<R: Read + Seek>(mut inner: R) -> Result<(Reader<R>, Header, u64)> {
    let mut first = [0u8; 4];
    inner.read_exact(&mut first)?;
    let big_endian = match (i32::from_le_bytes(first), i32::from_be_bytes(first)) {
        (84, _) => false,
        (_, 84) => true,
        _ => bail!("not a DCD file (its first record is not the 84-byte header)"),
    };
    inner.seek(SeekFrom::Start(0))?;
    let mut r = Reader { inner, big_endian };
    let head = r.record()?;
    ensure!(&head[0..4] == b"CORD", "not a coordinate DCD (header says {:?})", String::from_utf8_lossy(&head[0..4]));
    let control = |i: usize| int_at(&head, 4 + 4 * i, big_endian);
    let fixed = control(8);
    ensure!(fixed == 0, "DCDs with {fixed} fixed atoms are not supported");
    // CHARMM-format files (control 19 non-zero) say whether frames carry a cell.
    let unit_cell = control(19) != 0 && control(10) != 0;
    ensure!(control(19) == 0 || control(11) == 0, "4-D DCDs are not supported");
    r.record()?; // title
    let atoms = r.record()?;
    ensure!(atoms.len() == 4, "bad atom-count record");
    let atoms = int_at(&atoms, 0, big_endian);
    ensure!(atoms > 0, "the DCD has no atoms");
    let start = r.inner.stream_position()?;
    let end = r.inner.seek(SeekFrom::End(0))?;
    r.inner.seek(SeekFrom::Start(start))?;
    let atoms = atoms as usize;
    let frame_bytes = (if unit_cell { 56 } else { 0 }) + 3 * (atoms as u64 * 4 + 8);
    let frames = ((end - start) / frame_bytes) as usize;
    Ok((r, Header { atoms, frames, unit_cell }, frame_bytes))
}

/// The header of a DCD file: atom and frame counts.
pub fn header(path: &Path) -> Result<Header> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(open(std::io::BufReader::new(file))?.1)
}

/// Read the selected frames' coordinates (ångström).
pub fn read(path: &Path, selection: Selection) -> Result<(Header, Vec<Vec<Vec3>>)> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let (mut r, header, frame_bytes) = open(std::io::BufReader::new(file)).with_context(|| format!("reading {}", path.display()))?;
    let stride = selection.stride.max(1);
    let mut frames = Vec::new();
    for index in 0..header.frames {
        if frames.len() >= selection.max_frames {
            break;
        }
        if index % stride != 0 {
            r.inner.seek(SeekFrom::Current(frame_bytes as i64))?;
            continue;
        }
        if header.unit_cell {
            r.skip_record(48)?;
        }
        let x = r.floats(header.atoms)?;
        let y = r.floats(header.atoms)?;
        let z = r.floats(header.atoms)?;
        frames.push((0..header.atoms).map(|i| Vec3::new(x[i], y[i], z[i])).collect());
    }
    Ok((header, frames))
}

/// A stride that keeps a trajectory to about `max_frames` frames.
pub fn stride_for(frames: usize, max_frames: usize) -> usize {
    frames.div_ceil(max_frames.max(1)).max(1)
}
