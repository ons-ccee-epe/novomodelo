use super::super::NumberText;
use super::super::en::En;
use super::PtBr;

impl NumberText for PtBr {
    fn num_sci(&self, v: f64) -> String {
        En.num_sci(v)
    }

    fn num_fixed(&self, v: f64, decimals: usize) -> String {
        En.num_fixed(v, decimals)
    }
}
