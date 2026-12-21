//! The scratch file that holds the statistics of one table while its tiles are computed.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::mem;
use std::ops::Range;
use std::path::PathBuf;

use arrow::array::Float64Builder;

use super::StatisticsError;

/// A little-endian `u64` validity mask (bit `g` set when statistic `g` is `Some`)
/// followed by the 24 statistics as little-endian `f64` bits, 0 for `None`.
pub(crate) const SLOT_BYTES: usize = 8 + 24 * 8;

/// The slots of a table by measure and rank, slot `(measure, rank)` at byte
/// `(measure * rows + rank) * SLOT_BYTES`. A dropped spill removes its file.
pub(crate) struct ResultSpill {
    path: PathBuf,
    file: File,
    measures: usize,
    rows: usize,
}

fn word(slot: &[u8; SLOT_BYTES], index: usize) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| slot[8 * index + i]))
}

fn rank_of(slot: &[u8; SLOT_BYTES]) -> u32 {
    u32::from_le_bytes([slot[4], slot[5], slot[6], slot[7]])
}

impl ResultSpill {
    /// Creates the file and its parent directory, truncating a file left by a killed run.
    ///
    /// # Errors
    ///
    /// [`StatisticsError::Io`] naming the spill file.
    pub(crate) fn create(
        path: PathBuf,
        measures: usize,
        rows: usize,
    ) -> Result<Self, StatisticsError> {
        let opened = path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| {
                File::options()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(&path)
            });
        let file = match opened {
            Ok(file) => file,
            Err(source) => return Err(StatisticsError::Io { path, source }),
        };
        let spill = Self {
            path,
            file,
            measures,
            rows,
        };
        let length = (measures * rows * SLOT_BYTES) as u64;
        spill.file.set_len(length).map_err(|e| spill.error(e))?;
        Ok(spill)
    }

    fn error(&self, source: io::Error) -> StatisticsError {
        StatisticsError::Io {
            path: self.path.clone(),
            source,
        }
    }

    fn offset(&self, measure: usize, rank: usize) -> u64 {
        ((measure * self.rows + rank) * SLOT_BYTES) as u64
    }

    /// Writes `slots[i]` of `measure` at rank `ranks[i]`, one write per run of
    /// consecutive ranks; `buffer` is scratch.
    ///
    /// # Errors
    ///
    /// [`StatisticsError::Io`] naming the spill file.
    pub(crate) fn write_measure(
        &mut self,
        measure: usize,
        ranks: &[u32],
        slots: &[[Option<f64>; 24]],
        buffer: &mut Vec<u8>,
    ) -> Result<(), StatisticsError> {
        debug_assert!(measure < self.measures);
        debug_assert_eq!(ranks.len(), slots.len());
        buffer.clear();
        for (&rank, slot) in ranks.iter().zip(slots) {
            debug_assert!((rank as usize) < self.rows);
            let mask = slot
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_some())
                .fold(0_u64, |mask, (g, _)| mask | 1 << g);
            // The rank rides in the unused high half of the mask until the records are sorted.
            buffer.extend_from_slice(&(mask | u64::from(rank) << 32).to_le_bytes());
            for value in slot {
                buffer.extend_from_slice(&value.map_or(0, f64::to_bits).to_le_bytes());
            }
        }
        let (records, _) = buffer.as_chunks_mut::<SLOT_BYTES>();
        records.sort_unstable_by_key(rank_of);
        let mut start = 0;
        while start < records.len() {
            let first = rank_of(&records[start]);
            let mut end = start + 1;
            while end < records.len() && rank_of(&records[end]) == rank_of(&records[end - 1]) + 1 {
                end += 1;
            }
            for record in &mut records[start..end] {
                record[4..8].fill(0);
            }
            let offset = self.offset(measure, first as usize);
            self.file
                .seek(SeekFrom::Start(offset))
                .and_then(|_| self.file.write_all(records[start..end].as_flattened()))
                .map_err(|e| self.error(e))?;
            start = end;
        }
        Ok(())
    }

    /// Appends statistic `statistic` of the slots of `measure` at `ranks` to `out`,
    /// a null for `None`; `buffer` is scratch.
    ///
    /// # Errors
    ///
    /// [`StatisticsError::Io`] naming the spill file.
    pub(crate) fn read_statistic(
        &mut self,
        measure: usize,
        statistic: usize,
        ranks: Range<usize>,
        buffer: &mut Vec<u8>,
        out: &mut Float64Builder,
    ) -> Result<(), StatisticsError> {
        debug_assert!(measure < self.measures && ranks.end <= self.rows && statistic < 24);
        buffer.clear();
        buffer.resize(ranks.len() * SLOT_BYTES, 0);
        let offset = self.offset(measure, ranks.start);
        self.file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.file.read_exact(buffer))
            .map_err(|e| self.error(e))?;
        let (slots, _) = buffer.as_chunks::<SLOT_BYTES>();
        for slot in slots {
            if word(slot, 0) & 1 << statistic == 0 {
                out.append_null();
            } else {
                out.append_value(f64::from_bits(word(slot, 1 + statistic)));
            }
        }
        Ok(())
    }

    /// Closes and removes the file.
    ///
    /// # Errors
    ///
    /// [`StatisticsError::Io`] naming the spill file.
    pub(crate) fn remove(mut self) -> Result<(), StatisticsError> {
        let path = mem::take(&mut self.path);
        // Closed first: Windows refuses to remove an open file.
        drop(self);
        fs::remove_file(&path).map_err(|source| StatisticsError::Io { path, source })
    }
}

impl Drop for ResultSpill {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            // Only an error path gets here, and its first error is the one returned.
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
impl ResultSpill {
    /// The slots of `measure` in rank order.
    pub(crate) fn read_measure(
        &mut self,
        measure: usize,
    ) -> Result<Vec<[Option<f64>; 24]>, StatisticsError> {
        let mut slots = vec![[None; 24]; self.rows];
        let mut buffer = Vec::new();
        for g in 0..24 {
            let mut out = Float64Builder::new();
            self.read_statistic(measure, g, 0..self.rows, &mut buffer, &mut out)?;
            for (slot, value) in slots.iter_mut().zip(out.finish().iter()) {
                slot[g] = value;
            }
        }
        Ok(slots)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::cast_precision_loss)]
mod tests {
    use arrow::array::{Array, Float64Array, Float64Builder};
    use tempfile::TempDir;

    use super::ResultSpill;

    type Slots = Vec<[Option<f64>; 24]>;

    /// Slot (m, rank) holds 100 m + rank + g / 100, `None` at g = 3 of rank 1
    /// and infinity at g = 5 of rank 2.
    fn expected(measure: usize, rank: usize) -> [Option<f64>; 24] {
        std::array::from_fn(|g| match (rank, g) {
            (1, 3) => None,
            (2, 5) => Some(f64::INFINITY),
            _ => Some((100 * measure + rank) as f64 + g as f64 / 100.0),
        })
    }

    fn written(dir: &TempDir) -> ResultSpill {
        let mut spill =
            ResultSpill::create(dir.path().join("a/t.parquet.spill"), 2, 5).expect("creates");
        let mut buffer = Vec::new();
        for (measure, ranks) in [(0, [3, 0, 4, 1, 2]), (1, [1, 4, 0, 2, 3])] {
            let slots: Slots = ranks
                .iter()
                .map(|&r| expected(measure, r as usize))
                .collect();
            spill
                .write_measure(measure, &ranks, &slots, &mut buffer)
                .expect("writes");
        }
        spill
    }

    fn read(spill: &mut ResultSpill, measure: usize, g: usize, chunk: usize) -> Float64Array {
        let mut out = Float64Builder::new();
        let mut buffer = Vec::new();
        for start in (0..5).step_by(chunk) {
            spill
                .read_statistic(
                    measure,
                    g,
                    start..5.min(start + chunk),
                    &mut buffer,
                    &mut out,
                )
                .expect("reads");
        }
        out.finish()
    }

    #[test]
    fn a_spill_returns_every_slot_at_its_rank() {
        let dir = TempDir::new().expect("dir");
        let mut spill = written(&dir);
        for measure in 0..2 {
            for g in 0..24 {
                let column = read(&mut spill, measure, g, 5);
                for rank in 0..5 {
                    let found = column.is_valid(rank).then(|| column.value(rank).to_bits());
                    assert_eq!(
                        found,
                        expected(measure, rank)[g].map(f64::to_bits),
                        "{measure} {g} {rank}"
                    );
                }
            }
        }
        let path = dir.path().join("a/t.parquet.spill");
        spill.remove().expect("removes");
        assert!(!path.exists());
    }

    #[test]
    fn a_spill_column_read_in_chunks_equals_one_read() {
        let dir = TempDir::new().expect("dir");
        let mut spill = written(&dir);
        for measure in 0..2 {
            for g in [0, 3, 5, 23] {
                assert_eq!(
                    read(&mut spill, measure, g, 2),
                    read(&mut spill, measure, g, 5)
                );
            }
        }
    }
}
