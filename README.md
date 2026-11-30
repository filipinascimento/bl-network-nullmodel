<h1 align="center">Network Null Model</h1>

<p align="center">
  Generates an ensemble of null-model networks (Erdos-Renyi, Barabasi-Albert or configuration model) matching an input network, using igraph.
</p>

<p align="center">
  <a href="https://github.com/brainlife/abcd-spec"><img src="https://img.shields.io/badge/ABCD_Spec-v1.1-green.svg" alt="ABCD Spec v1.1"></a>
  <a href="https://doi.org/10.25663/brainlife.app.277"><img src="https://img.shields.io/badge/Brainlife-brainlife.app.277-blue.svg" alt="Run on brainlife.io"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-see_LICENSE-lightgrey.svg" alt="License"></a>
</p>

## At a glance

<!-- brainlife-app:begin (adapted from the App manifest; update it alongside the runner) -->

> **Generates an ensemble of null-model networks (Erdos-Renyi, Barabasi-Albert or configuration model) matching an input network, using igraph.**

Reads a network (JGF) and, for each network in it, generates count random realisations with the chosen null model; weights can be ignored, sampled or averaged from the original. Use it to build null distributions for network measures computed on connectomes.

| | |
|---|---|
| **Inputs** | `generic/network` |
| **Outputs** | `generic/network` |
| **Container** | `filsilva/cxnetwork:0.2.0` |
| **Resources** | 1 CPUs |
| **Run it** | [doi.org/10.25663/brainlife.app.277](https://doi.org/10.25663/brainlife.app.277) |

#### Inputs

| Input | Datatype | Required | Description |
|---|---|---|---|
| `network` | `generic/network` | yes | Input network |

#### Outputs

| Output | Datatype | Description |
|---|---|---|
| `output` | `generic/network` | Network file containing the realizations of the null-model. |

<details>
<summary><b>Parameters</b> (4)</summary>

| Parameter | Type | Default | Description |
|---|---|---|---|
| `count` | positive integer | `100` | Number of realizations per input graph. |
| `method` | enum | `random` | Model to generate the null samples. - random: ER network with same number of nodes and edges as the original network. - barabasi: Scale-free model with similar number of nodes and edges as the original network. - configuration: Generates a network with same (or similar) degree sequence as the original. Options: `random`, `barabasi`, `configuration`. |
| `weights` | enum | `ignore` | How weights should be handled? Options: `ignore`, `sample`, `average`. |
| `configuration-method` | enum | `simple` | Configuration-model sampler: `simple` can create loops or parallel edges; `no_multiple` avoids them; `vl` uses the Viger–Latapy sampler and requires an undirected graph. |

</details>

<!-- brainlife-app:end -->

## Running the App

### On brainlife.io

Open the App at [doi.org/10.25663/brainlife.app.277](https://doi.org/10.25663/brainlife.app.277), choose `generic/network` from your project, set the parameters and press **Execute**. The results are saved to your project as `generic/network`.

### Locally

The launcher uses `singularity` (or a compatible `singularity` command provided by Apptainer) with `filsilva/cxnetwork:0.2.0`.

1. Clone this repository.
2. Create `config.json` with the paths to your inputs and the parameters:

   ```json
   {
       "network": "/path/to/network/network",
       "count": 100,
       "method": "random",
       "weights": "ignore",
       "configuration-method": "simple"
   }
   ```

3. Run `./main`. The result is `output/network.json.gz`.

To try the bundled data, copy `config-sample.json` to `config.json` before running `./main`.

### Ensemble and weight handling

Realizations are grouped in input order. Each graph carries zero-based
`null-models-source-index` and `null-models-sample-index` attributes. If downstream
reporting expects one ensemble for one observed graph, pass a single input graph.

`sample` draws with replacement from the input weights; `average` uses their mean.
The rule applies to every generated edge, even when the input and output edge
counts differ. The Barabási–Albert model is approximate in edge count.

For directed `no_multiple`, if the legacy igraph sampler rejects a feasible
degree sequence and the input graph is simple, the runner falls back to a
bounded degree-preserving rewire of the input topology. This preserves both
in- and out-degrees and excludes loops and parallel edges; it does not guarantee
a uniform sample. The fallback requires a simple input graph.

## Citing

If you use this App, please cite it, the software it builds on and brainlife.io:

- Network Null Model. brainlife.io App. [doi:10.25663/brainlife.app.277](https://doi.org/10.25663/brainlife.app.277)
- Barabasi A-L. Network science. Cambridge University Press (2016).
- Barabási, Albert-László. Network science. Cambridge university press, 2016. Harvard [http://barabasi.com/networksciencebook/](http://barabasi.com/networksciencebook/)
- Hayashi S, Caron BA, Heinsfeld AS, et al. brainlife.io: a decentralized and open-source cloud platform to support neuroscience research. *Nature Methods* 21:809–813 (2024). [doi:10.1038/s41592-024-02237-2](https://doi.org/10.1038/s41592-024-02237-2)
- Avesani P, McPherson B, Hayashi S, et al. The open diffusion data derivatives, brain data upcycling via integrated publishing of derivatives and reproducible open cloud services. *Scientific Data* 6:69 (2019). [doi:10.1038/s41597-019-0073-y](https://doi.org/10.1038/s41597-019-0073-y)

## Authors

- [Filipi N. Silva](https://filipinascimento.github.io)

**Contributors**

- [Franco Pestilli](https://liberalarts.utexas.edu/psychology/faculty/fp4834)

## Funding

[![Wellcome-226486/Z/22/Z](https://img.shields.io/badge/Wellcome-226486%2FZ%2F22%2FZ-purple.svg)](https://wellcome.org/)
[![NIH-NINDS-U24NS140384](https://img.shields.io/badge/NIH_NINDS-U24NS140384-green.svg)](https://reporter.nih.gov/project-details/11261037)
[![NIH-NINDS-UM1NS132207](https://img.shields.io/badge/NIH_NINDS-UM1NS132207-green.svg)](https://reporter.nih.gov/project-details/11411328)
[![NIH-NIBIB-R01EB029272](https://img.shields.io/badge/NIH_NIBIB-R01EB029272-green.svg)](https://reporter.nih.gov/project-details/10262925)
[![NIH-NIBIB-R01EB030896](https://img.shields.io/badge/NIH_NIBIB-R01EB030896-green.svg)](https://reporter.nih.gov/project-details/10428625)
[![NIH-NIMH-R01MH126699](https://img.shields.io/badge/NIH_NIMH-R01MH126699-green.svg)](https://reporter.nih.gov/project-details/10460628)
[![NIH-NIDCD-R01DC020088](https://img.shields.io/badge/NIH_NIDCD-R01DC020088-green.svg)](https://reporter.nih.gov/project-details/11140284)
[![NSF-BCS-1734853](https://img.shields.io/badge/NSF_BCS-1734853-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1734853)
[![NSF-BCS-2203524](https://img.shields.io/badge/NSF_BCS-2203524-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2203524)
[![NSF-IIS-1636893](https://img.shields.io/badge/NSF_IIS-1636893-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1636893)
[![NSF-OAC-2148729](https://img.shields.io/badge/NSF_OAC-2148729-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2148729)
[![NSF-IIS-1912270](https://img.shields.io/badge/NSF_IIS-1912270-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1912270)
[![NSF-IIS-2148700](https://img.shields.io/badge/NSF_IIS-2148700-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2148700)
[![NSF-OAC-1916518](https://img.shields.io/badge/NSF_OAC-1916518-blue.svg)](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1916518)

<sub>brainlife.io, which runs this App, is publicly funded by Wellcome, the U.S. National Institutes of Health and the U.S. National Science Foundation; acknowledging that support helps keep it running.</sub>

## License

See [LICENSE](LICENSE).
