//! Neumaier compensated summation.

/// Running Neumaier sum, starting at +0.0.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NeumaierSum {
    sum: f64,
    compensation: f64,
}

impl NeumaierSum {
    pub(crate) const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    pub(crate) fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.compensation += (self.sum - t) + x;
        } else {
            self.compensation += (x - t) + self.sum;
        }
        self.sum = t;
    }

    pub(crate) fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

#[cfg(test)]
mod tests {
    use super::NeumaierSum;

    #[test]
    fn the_compensated_sum_keeps_the_term_a_naive_sum_drops() {
        let terms = [1e16, 1.0, -1e16];
        let mut sum = NeumaierSum::new();
        for x in terms {
            sum.add(x);
        }
        let naive: f64 = terms.iter().fold(0.0, |acc, x| acc + x);
        assert_eq!(naive.to_bits(), 0.0_f64.to_bits());
        assert_eq!(sum.total().to_bits(), 1.0_f64.to_bits());
    }
}
