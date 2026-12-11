# FRBop

Unified command-line entrypoint for FRB optimisation tools in this repository.

## Install

From repository root:

```bash
pip install -e .
```

Install optional dependency bundles as needed:

```bash
pip install -e ".[dm]"
pip install -e ".[rm]"
pip install -e ".[scint]"
pip install -e ".[scatt]"
pip install -e ".[sn]"
```
sn requires the separate installation of [ILEX](https://github.com/tdial2000/ILEX). Optional [FIRES](https://github.com/JoelBalzan/FIRES) installation for final dynamic spectrum, pulse and PA profile viewing. 

Or install everything listed:

```bash
pip install -e ".[all]"
```

## Usage

```bash
frbop --help
frbop dm --help
frbop rm --help
frbop scint --help
frbop scatt --help
frbop sn --help
```

Forward any existing script arguments after the subcommand:

```bash
frbop dm --stokes-i I.npy --freq freq.npy --time time.npy
frbop rm -i I.npy -q Q.npy -u U.npy --freq freq.npy
frbop scint FRB_250607_htr_dsI.npy --freq FRB_250607_htr_freq.npy
frbop scatt FRB_250607_htr_dsI.npy --freq FRB_250607_htr_freq.npy
frbop sn -x xpol.npy -y ypol.npy -p parameters.txt
frbop ds-plot -c ds.npy --freq freq.npy --time time.npy --mode lv qu
frbop sim-plot compare layout.toml -o sims.pdf
```

## Paper figures

`examples/frb20250607a/make_figures.sh` rebuilds every figure of the FRB 20250607A paper; its README lists
which command makes which figure.

## DM optimisation and SHRINE-II

The structure-maximising and S/N-maximising methods of `frbop dm` use SHRINE-II (Balzan et al., in prep.), copied
into `src/frbop/dmop/SHRINE2` (see `VENDORED.md` there). The structure method quotes the DM as d_fit ± σ_DM, the
1-sigma uncertainty of SHRINE-II, from profiles made with fractional, circular channel shifts and the delays of the
channels actually summed. The old SHRINE (`src/frbop/dmop/SHRINE`) is no longer used and is not tracked.
