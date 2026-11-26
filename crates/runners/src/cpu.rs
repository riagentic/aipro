//! The CPU reserve: cores no engine may run on, so the desktop, games and
//! other apps stay responsive however hard aipro works — the CPU's version
//! of a GPU's display reserve. A low priority alone was not enough:
//! llama.cpp in hybrid mode on every core left the others only SMT siblings
//! and shared memory ports, and aipro's own window missed its heartbeat for
//! seconds. The CPU layout in, the CPUs engines may use out.

/// One logical CPU and the physical core it belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cpu {
    pub cpu: u32,
    /// `"<package>:<core id>"`.
    pub core: String,
}

/// A quarter of the cores, 2 at least, 4 at most (both SMT threads each).
pub fn reserved_cores(cores: usize) -> usize {
    if cores <= 2 { 0 } else { ((cores + 2) / 4).clamp(2, 4) }
}

/// The logical CPUs engines may use, and how many cores that is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnginesCpus {
    pub cpus: Vec<u32>,
    pub cores: usize,
}

/// Whole cores, the lowest kept free (core 0 takes most interrupts).
pub fn engines_cpus(cpus: &[Cpu]) -> EnginesCpus {
    let mut sorted: Vec<&Cpu> = cpus.iter().collect();
    sorted.sort_by_key(|c| c.cpu);
    let mut cores: Vec<&str> = Vec::new();
    for c in sorted {
        if !cores.contains(&c.core.as_str()) {
            cores.push(&c.core);
        }
    }
    let free = &cores[reserved_cores(cores.len())..];
    let mut out: Vec<u32> = cpus.iter().filter(|c| free.contains(&c.core.as_str())).map(|c| c.cpu).collect();
    out.sort_unstable();
    EnginesCpus { cpus: out, cores: free.len() }
}

/// `"4-15,20-31"` — taskset's list form.
pub fn cpu_list(cpus: &[u32]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < cpus.len() {
        let mut j = i;
        while j + 1 < cpus.len() && cpus[j + 1] == cpus[j] + 1 {
            j += 1;
        }
        out.push(if i == j { cpus[i].to_string() } else { format!("{}-{}", cpus[i], cpus[j]) });
        i = j + 1;
    }
    out.join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// n cores with SMT: CPU i and i+n are one core.
    fn smt(n: u32) -> Vec<Cpu> {
        (0..2 * n).map(|cpu| Cpu { cpu, core: format!("0:{}", cpu % n) }).collect()
    }

    // cpu.test.ts
    #[test]
    fn a_quarter_of_the_cores_2_to_4_none_on_tiny_cpus() {
        assert_eq!([2, 4, 8, 16, 64].map(reserved_cores), [0, 2, 2, 4, 4]);
    }

    // cpu.test.ts
    #[test]
    fn whole_low_cores_stay_free_siblings_too() {
        let e = engines_cpus(&smt(16));
        assert_eq!(cpu_list(&e.cpus), "4-15,20-31");
        assert_eq!(e.cores, 12);
        assert_eq!(engines_cpus(&[]), EnginesCpus { cpus: vec![], cores: 0 });
    }

    // cpu.test.ts
    #[test]
    fn cpu_list_ranges_and_singles() {
        assert_eq!(cpu_list(&[0, 1, 2, 5, 7, 8]), "0-2,5,7-8");
        assert_eq!(cpu_list(&[]), "");
    }
}
