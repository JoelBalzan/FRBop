"""Reference FRB samples for the sigma_RM / RM vs tau comparison (Feng+ 2022, Uttarkar+ 2024/2026,
Pandhi+ 2026, Balzan et al. 2026) and the --tau-name defaults taken from them."""

import argparse
from typing import Dict, List, Optional

import astropy.units as u
from astropy.coordinates import SkyCoord


def _radec(
	ra_str: str,
	dec_str: Optional[str] = None,
) -> Dict[str, float]:
	"""
	Parse coordinates into {'ra': deg, 'dec': deg}.

	Accepts either:
	  - a single combined string, e.g. "01h16m24.99s +20d37m56.55s"
	  - separate RA/Dec strings in any of astropy's sexagesimal formats.
	"""
	if dec_str is None:
		c = SkyCoord(
			ra_str,
			frame="icrs",
			unit=(u.hourangle, u.deg),
		)
	else:
		c = SkyCoord(
			ra=ra_str,
			dec=dec_str,
			frame="icrs",
			unit=(u.hourangle, u.deg),
		)

	return {"ra": c.ra.deg, "dec": c.dec.deg}


# ---------------------------------------------------------------------------
# Reference samples
# ---------------------------------------------------------------------------

# Pandhi+ (2026) — FRB 20220529A
PANDHI2026_SAMPLE = [
	{
		"name": "FRB 20220529A",
		"z": 0.1839,
		"nu_centre": 600,
		"rm": -4.4,
		"rm_err": 0.4,
		"sigma_rm": 2.50,
		"sigma_rm_err": 0.02,
		"tau": 0.43,
		"tau_err": 0.01,
		**_radec("01h16m24.99s +20d37m56.55s"),
	},
]


PANDHI2026_SUBBURST_SAMPLE = [

    {
        "name": "FRB 20220529A_burst2",
        "z": 0.1839,
        "nu_centre": 600,
        "rm": 43.0,
        "rm_err": 1.0,
        "sigma_rm": 2.50,
        "sigma_rm_err": 0.02,
        "tau": 1.43,
        "tau_err": 0.09,
        **_radec("01h16m24.99s +20d37m56.55s"),
    },

    {
        "name": "FRB 20220529A_burst5",
        "z": 0.1839,
        "nu_centre": 600,
        "rm": -4.4,
        "rm_err": 0.4,
        "sigma_rm": 2.50,
        "sigma_rm_err": 0.02,
        "tau": 0.41,
        "tau_err": 0.02,
        **_radec("01h16m24.99s +20d37m56.55s"),
    },

    {
        "name": "FRB 20220529A_burst13",
        "z": 0.1839,
        "nu_centre": 600,
        "rm": -3.5,
        "rm_err": 0.5,
        "sigma_rm": 2.50,
        "sigma_rm_err": 0.02,
        "tau": 0.43,
        "tau_err": 0.01,
        **_radec("01h16m24.99s +20d37m56.55s"),
    },

    {
        "name": "FRB 20220529A_burst16",
        "z": 0.1839,
        "nu_centre": 600,
        "rm": 7.0,
        "rm_err": 1.0,
        "sigma_rm": 2.50,
        "sigma_rm_err": 0.02,
        "tau": 1.96,
        "tau_err": 0.01,
        **_radec("01h16m24.99s +20d37m56.55s"),
    },

]


# name           RM      sigma_RM   sigma_RM_err  tau      tau_err
# FRB 20121102A  81542   30.9       0.4          <0.43     -
# FRB 20180301A    546    6.3       0.4          -         -
# FRB 20180916B   -115    0.12      0.01          0.009     -
# FRB 20190303A   -411    3.6       0.1           0.19      0.04
# FRB 20190417A   4681    6.1       0.5           0.21      0.06
# FRB 20190520B   2759  218.9      10.2           9.8       2.0
# FRB 20201124A   -684    2.5       0.1           0.59      -
#
# A negative tau marks an upper limit. None means no tau measurement.

FENG2022_SAMPLE = [
	{
		"name": "FRB 20121102A",
		"z": 0.19273,
		"nu_centre": 1300,
		"rm": 81542.0,
		"rm_err": 9.48,
		"sigma_rm": 30.9,
		"sigma_rm_err": 0.4,
		"tau": -0.43,
		"tau_err": None,
		**_radec("05h32m09s +33d05m13s"),
	},
	{
		"name": "FRB 20180301A",
		"z": 0.3304,
		"nu_centre": 1300,
		"rm": 546.0,
		"rm_err": 2.86,
		"sigma_rm": 6.3,
		"sigma_rm_err": 0.4,
		"tau": None,
		"tau_err": None,
		**_radec("06h12m43.4s +04d33m44.8s"),
	},
	{
		"name": "FRB 20180916B",
		"z": 0.0337,
		"nu_centre": 1300,
		"rm": -115.0,
		"rm_err": 0.15,
		"sigma_rm": 0.12,
		"sigma_rm_err": 0.01,
		"tau": 0.009,
		"tau_err": None,
		**_radec("01h56m40.8s +65d44m24s"),
	},
	{
		"name": "FRB 20190303A",
		"z": 0.0640,
		"nu_centre": 1300,
		"rm": -411.0,
		"rm_err": 6.6,
		"sigma_rm": 3.6,
		"sigma_rm_err": 0.1,
		"tau": 0.19,
		"tau_err": 0.04,
		**_radec("13:52:19.200 +48:15:00.00"),
	},
	{
		"name": "FRB 20190417A",
		"z": 0.12817,
		"nu_centre": 1300,
		"rm": 4681.0,
		"rm_err": 3.95,
		"sigma_rm": 6.1,
		"sigma_rm_err": 0.5,
		"tau": 0.21,
		"tau_err": 0.06,
		**_radec("19:38:52.800 +59:24:36.00"),
	},
	{
		"name": "FRB 20190520B",
		"z": 0.241,
		"nu_centre": 1300,
		"rm": 2759.0,
		"rm_err": 86.4,
		"sigma_rm": 218.9,
		"sigma_rm_err": 10.2,
		"tau": 9.8,
		"tau_err": 2.0,
		**_radec("16:02:04.270 -11:17:17.32"),
	},
	{
		"name": "FRB 20201124A",
		"z": 0.098,
		"nu_centre": 1300,
		"rm": -684.0,
		"rm_err": 0.67,
		"sigma_rm": 2.5,
		"sigma_rm_err": 0.1,
		"tau": 0.59,
		"tau_err": None,
		**_radec("05:07:57.600 +26:11:24.00"),
	},
]


UTTARKAR2024_SAMPLE = [
	{
		"name": "FRB 20180924B",
		"nu_centre": 1271,
		"rm": 22,
		"rm_err": 2,
		"z": 0.3214,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 5.17,
		"sigma_rm_prime_upper": 4.01,
		"tau": 0.91,
		"tau_err_low": 0.07,
		"tau_err_high": 0.06,
		**_radec("21:44:25.255 -40:54:00.10"),
	},
	{
		"name": "FRB 20190102C",
		"nu_centre": 1271,
		"rm": -105,
		"rm_err": 1,
		"z": 0.29,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 5.52,
		"sigma_rm_prime_upper": 4.39,
		"tau": 0.84,
		"tau_err_low": 0.03,
		"tau_err_high": 0.05,
		**_radec("21:29:39.760 -79:28:32.50"),
	},
	{
		"name": "FRB 20190608B",
		"nu_centre": 1271,
		"rm": 353,
		"rm_err": 2,
		"z": 0.1178,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 5.42,
		"sigma_rm_prime_upper": 4.81,
		"tau": 0.93,
		"tau_err_low": 0.06,
		"tau_err_high": 0.05,
		**_radec("22:16:04.770 -07:53:53.70"),
	},
	{
		"name": "FRB 20190611B",
		"nu_centre": 1271,
		"rm": 20,
		"rm_err": 4,
		"z": 0.378,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 6.41,
		"sigma_rm_prime_upper": 5.48,
		"tau": 0.85,
		"tau_err_low": 0.04,
		"tau_err_high": 0.06,
		**_radec("21:22:58.940 -79:23:51.30"),
	},
	{
		"name": "FRB 20190711A",
		"nu_centre": 1271,
		"rm": 9,
		"rm_err": 2,
		"z": 0.522,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 8.64,
		"sigma_rm_prime_upper": 8.93,
		"tau": 0.85,
		"tau_err_low": 0.20,
		"tau_err_high": 0.10,
		**_radec("21:57:40.62 -80:21:28.80"),
	},
	{
		"name": "FRB 20191001A",
		"nu_centre": 1271,
		"rm": 55.5,
		"rm_err": 9,
		"z": 0.23,
		"sigma_rm": 4.1,
		"sigma_rm_err_low": 0.10,
		"sigma_rm_err_high": 0.09,
		"sigma_rm_upper": None,
		"sigma_rm_prime_upper": 2.8,
		"tau": 0.6,
		"tau_err_low": 0.03,
		"tau_err_high": 0.06,
		**_radec("21:33:24.313 -54:44:51.86"),
	},
]


UTTARKAR2026_SAMPLE = [
	{
		"name": "FRB 20191228A",
		**_radec("22:57:43.327", "-29:35:38.82"),
		"nu_centre": 1272,
		"z": 0.2432,
		"rm": 11.3,
		"rm_err": 0.8,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 5.17,
		"sigma_rm_prime_upper": 3.93,
		"tau": 5.69,
		"tau_err_low": 0.14,
		"tau_err_high": 0.15,
	},
	{
		"name": "FRB 20200430A",
		**_radec("15:18:49.549", "+12:22:34.784"),
		"nu_centre": 864,
		"z": 0.161,
		"rm": 195.3,
		"rm_err": 0.6,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 4.41,
		"sigma_rm_prime_upper": 3.51,
		"tau": 7.27,
		"tau_err_low": 0.21,
		"tau_err_high": 0.20,
	},
	{
		"name": "FRB 20210117A",
		**_radec("22:39:55.007", "-16:09:05.203"),
		"nu_centre": 1272,
		"z": 0.214,
		"rm": -45.4,
		"rm_err": 0.7,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 3.05,
		"sigma_rm_prime_upper": 2.25,
		"tau": 0.09,
		"tau_err_low": 0.06,
		"tau_err_high": 0.07,
	},
	{
		"name": "FRB 20210320C",
		**_radec("13:37:50.104", "-16:07:21.611"),
		"nu_centre": 864,
		"z": 0.28,
		"rm": 288.8,
		"rm_err": 0.2,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": None,
		"sigma_rm_prime_upper": None,
		"tau": 0.38,
		"tau_err_low": 0.18,
		"tau_err_high": 0.20,
	},
	{
		"name": "FRB 20210407E",
		**_radec("05:14:36.230", "+27:03:29.73"),
		"nu_centre": 1272,
		"z": None,
		"rm": -8.9,
		"rm_err": 0.5,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 2.53,
		"sigma_rm_prime_upper": 1.98,
		"tau": 0.27,
		"tau_err_low": 0.15,
		"tau_err_high": 0.04,
	},
	{
		"name": "FRB 20210912A",
		**_radec("23:23:10.441", "-30:24:20.089"),
		"nu_centre": 1272,
		"z": None,
		"rm": 5.7,
		"rm_err": 0.4,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 5.06,
		"sigma_rm_prime_upper": 4.30,
		"tau": 0.45,
		"tau_err_low": 0.02,
		"tau_err_high": 0.02,
	},
	{
		"name": "FRB 20220501C",
		**_radec("23:29:30.987", "-32:29:26.63"),
		"nu_centre": 864,
		"z": 0.381,
		"rm": 35.2,
		"rm_err": 0.4,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 2.07,
		"sigma_rm_prime_upper": 1.38,
		"tau": None,
		"tau_err_low": None,
		"tau_err_high": None,
	},
	{
		"name": "FRB 20220610A",
		**_radec("23:24:17.583", "-33:30:49.859"),
		"nu_centre": 1272,
		"z": 1.015,
		"rm": 217.0,
		"rm_err": 2.0,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 1.70,
		"sigma_rm_prime_upper": 1.19,
		"tau": 0.54,
		"tau_err_low": 0.05,
		"tau_err_high": 0.03,
	},
	{
		"name": "FRB 20220725A",
		**_radec("23:33:15.649", "-35:59:24.92"),
		"nu_centre": 920,
		"z": 0.1926,
		"rm": -26.0,
		"rm_err": 2.0,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 4.13,
		"sigma_rm_prime_upper": 3.22,
		"tau": 2.40,
		"tau_err_low": 0.12,
		"tau_err_high": 0.12,
	},
	{
		"name": "FRB 20221106A",
		**_radec("03:46:49.154", "-25:34:11.316"),
		"nu_centre": 1632,
		"z": 0.204,
		"rm": -445.0,
		"rm_err": 1.0,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 10.04,
		"sigma_rm_prime_upper": 8.38,
		"tau": None,
		"tau_err_low": None,
		"tau_err_high": None,
	},
	{
		"name": "FRB 20230526A",
		**_radec("01:28:55.828", "-52:43:02.39"),
		"nu_centre": 1272,
		"z": 0.157,
		"rm": 613.0,
		"rm_err": 2.0,
		"sigma_rm": 12.62,
		"sigma_rm_err_low": 0.23,
		"sigma_rm_err_high": 0.25,
		"sigma_rm_upper": None,
		"sigma_rm_prime": 11.23,
		"sigma_rm_prime_err_low": 1.04,
		"sigma_rm_prime_err_high": 0.83,
		"tau": 1.39,
		"tau_err_low": 0.04,
		"tau_err_high": 0.04,
	},
	{
		"name": "FRB 20230718A",
		**_radec("08:32:38.863", "-40:27:06.955"),
		"nu_centre": 1272,
		"z": 0.035,
		"rm": 243.0,
		"rm_err": 1.0,
		"sigma_rm": None,
		"sigma_rm_err": None,
		"sigma_rm_upper": 5.91,
		"sigma_rm_prime_upper": 5.38,
		"tau": None,
		"tau_err_low": None,
		"tau_err_high": None,
	},
]


# Balzan et al. (2026) — FRB 20250607A
BALZAN2026_SAMPLE = [
	{
		"name": "FRB 20250607A",
		**_radec("02:32:43.44488639", "-39:20:27.9387337"),
		"z": 0.2106,
		"nu_centre": 919.5,
		"rm": -428.2,
		"rm_err": 0.14,
		"sigma_rm": 3.556142,
		"sigma_rm_err": 0.033343,
		"tau": 1.25,
		"tau_err": 0.02,
	},
]


def _find_in_sample(name: str, *samples: List[Dict]) -> Optional[Dict]:
	"""Return the first entry matching name across one or more samples."""
	for sample in samples:
		for src in sample:
			if src["name"] == name:
				return src
	return None


def apply_named_defaults(
	args: argparse.Namespace,
	parser: argparse.ArgumentParser,
) -> None:
	"""
	Fill CLI defaults from a known source when --tau-name is used.
	Explicit CLI flags always win.
	"""
	src = _find_in_sample(
		args.tau_name,
		BALZAN2026_SAMPLE,
		PANDHI2026_SAMPLE,
	)

	if src is None:
		return

	field_map = {
		"ra": "ra",
		"dec": "dec",
		"z": "z",
		"rm": "rm",
		"tau": "tau",
		"tau_err": "tau_err",
	}

	for arg_field, src_field in field_map.items():
		if getattr(args, arg_field, None) == parser.get_default(arg_field):
			val = src.get(src_field)
			if val is not None:
				setattr(args, arg_field, val)

	if (
		src.get("nu_centre") is not None
		and args.tau_freq == parser.get_default("tau_freq")
	):
		args.tau_freq = src["nu_centre"]
