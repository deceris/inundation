# Trajkovic et al. (1999) pressure heads, digitised

Laboratory pressure heads of Trajkovic, B., Ivetić, M., Calomino, F., D'Ippolito, A. (1999)
"Investigation of transition from free surface to pressurized flow in a circular pipe",
Water Sci. Technol. 39(9):105–112, doi:10.2166/wst.1999.0453, as digitised by B. R. Hodges.

Source: Hodges, B. R. (2020) "PipeAC code and supporting data", Texas Data Repository,
doi:10.18738/T8/5GJ6ST, archive `PipeAC_20200513.zip`, folder `validation/`. Released as
public domain software (the archive's `readme.txt`); the dataset is listed under CC0 1.0.
The files are copied unchanged, renamed:

| File here | File in the archive | What |
| --- | --- | --- |
| `trajkovic_fig3_p7.csv` | `Trajkovic_p7_figure3upper.csv` | Fig. 3 upper, tap P7, Type A, gate reopened to 0.008, 0.015 and 0.028 m |
| `trajkovic_fig3_p5.csv` | `Trajkovic_p5_figure_3lower.csv` | Fig. 3 lower, tap P5, the same three runs |
| `trajkovic_fig4.csv` | `Trajkovic_Acases_figure_4.csv` | Fig. 4, taps P3 to P7, Type A4 |

Columns: time in seconds after the downstream gate shuts, then the head above the pipe
bottom in metres at the tap. Used by `inundation/bench/network_stress.py`.
