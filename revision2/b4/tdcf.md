# B4: normalised min t-DCF, mean ± sd over seeds (ASV threshold 0.356652; EER in revision2/b4/tdcf.json)

| Table | System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|---|
| Table 3 | ECAPA | 2019 PA | 0.928 ± 0.035 | 0.977 ± 0.029 | 0.951 ± 0.013 | 0.978 ± 0.012 |
| Table 3 | ECAPA | 2017 V2 train | 0.510 ± 0.014 | 0.984 ± 0.018 | 0.796 ± 0.019 | 0.731 ± 0.085 |
| Table 3 | ECAPA | ReMASC, 3k | 0.415 ± 0.024 | 0.572 ± 0.057 | 0.741 ± 0.026 | 0.748 ± 0.053 |
| Table 3 | ECAPA | ReMASC Core | 0.369 ± 0.009 | 0.426 ± 0.031 | 0.739 ± 0.035 | 0.697 ± 0.034 |
| Table 3 | AASIST | 2019 PA | 0.685 ± 0.044 | 0.984 ± 0.007 | 0.991 ± 0.008 | 0.987 ± 0.014 |
| Table 3 | AASIST | 2017 V2 train | 0.686 ± 0.039 | 0.982 ± 0.004 | 0.914 ± 0.001 | 0.854 ± 0.024 |
| Table 3 | AASIST | ReMASC, 3k | 0.643 ± 0.021 | 0.579 ± 0.045 | 0.927 ± 0.052 | 0.920 ± 0.023 |
| Table 3 | AASIST | ReMASC Core | 0.600 ± 0.020 | 0.481 ± 0.033 | 0.832 ± 0.028 | 0.906 ± 0.016 |
| Table 3 | LCNN | 2019 PA | 0.863 ± 0.001 | 0.995 ± 0.005 | 0.988 ± 0.011 | 1.000 ± 0.000 |
| Table 3 | LCNN | 2017 V2 train | 0.689 ± 0.015 | 0.965 ± 0.019 | 0.897 ± 0.093 | 0.804 ± 0.092 |
| Table 3 | LCNN | ReMASC, 3k | 0.923 ± 0.024 | 0.581 ± 0.030 | 0.847 ± 0.020 | 0.938 ± 0.044 |
| Table 3 | LCNN | ReMASC Core | 0.873 ± 0.009 | 0.554 ± 0.019 | 0.871 ± 0.079 | 0.927 ± 0.026 |
| Table 3 | GMM | 2019 PA | 0.947 ± 0.003 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.934 ± 0.020 |
| Table 3 | GMM | 2017 V2 train | 0.403 ± 0.006 | 0.985 ± 0.024 | 0.997 ± 0.001 | 0.857 ± 0.009 |
| Table 3 | GMM | ReMASC, 3k | 0.814 ± 0.030 | 0.947 ± 0.040 | 1.000 ± 0.000 | 0.994 ± 0.001 |
| Table 3 | GMM | ReMASC Core | 0.713 ± 0.024 | 0.909 ± 0.006 | 1.000 ± 0.000 | 0.941 ± 0.008 |
| Table 5 | Reference: 2019 PA | 0.935 ± 0.061 | 0.967 ± 0.033 | 0.968 ± 0.020 | 0.978 ± 0.012 |
| Table 5 | Reference: ReMASC Core | 0.408 ± 0.026 | 0.460 ± 0.029 | 0.749 ± 0.006 | 0.717 ± 0.025 |
| Table 5 | Reference: 2017 V2 train (360k) | 0.461 ± 0.077 | 0.969 ± 0.012 | 0.674 ± 0.024 | 0.616 ± 0.064 |
| Table 5 | Reference: 2017 V2 train + dev (360k) | 0.292 ± 0.032 | 0.888 ± 0.035 | 0.858 ± 0.010 | 0.786 ± 0.057 |
| Table 5 | Second hop only (control) | 0.871 ± 0.015 | 0.996 ± 0.004 | 0.911 ± 0.013 | 0.893 ± 0.015 |
| Table 5 | Non-linearity only | 0.975 ± 0.017 | 1.000 ± 0.000 | 0.994 ± 0.009 | 1.000 ± 0.000 |
| Table 5 | Linear response only | 0.502 ± 0.037 | 0.923 ± 0.002 | 0.990 ± 0.005 | 0.958 ± 0.018 |
| Table 5 | bass roll-off only | 0.698 ± 0.028 | 0.989 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Table 5 | treble roll-off only | 0.925 ± 0.002 | 0.967 ± 0.004 | 0.989 ± 0.001 | 0.998 ± 0.001 |
| Table 5 | resonances only | 0.715 ± 0.025 | 0.946 ± 0.019 | 0.982 ± 0.006 | 0.985 ± 0.006 |
| Table 5 | bass + treble roll-off | 0.677 ± 0.016 | 0.967 ± 0.002 | 0.996 ± 0.001 | 0.990 ± 0.008 |
| Table 5 | control: first-order high-pass | 0.636 ± 0.007 | 0.990 ± 0.001 | 0.987 ± 0.002 | 1.000 ± 0.000 |
| Table 5 | Linear + non-linearity | 0.435 ± 0.023 | 0.975 ± 0.019 | 0.970 ± 0.009 | 0.988 ± 0.006 |
| Table 5 | Full RLS | 0.413 ± 0.023 | 0.969 ± 0.008 | 0.967 ± 0.031 | 0.920 ± 0.019 |
| Table 5 | RawBoost instead of the loudspeaker | 0.904 ± 0.020 | 0.994 ± 0.001 | 0.919 ± 0.015 | 0.994 ± 0.000 |
| Table 5 | Measured headphones instead of the loudspeaker | 0.686 ± 0.022 | 0.909 ± 0.015 | 0.999 ± 0.001 | 0.997 ± 0.000 |
| Table 5 | Half measured headphones, half RLS | 0.458 ± 0.026 | 0.962 ± 0.018 | 0.977 ± 0.009 | 0.992 ± 0.002 |
| Table 5 | Small-loudspeaker ranges only | 0.567 ± 0.007 | 0.983 ± 0.004 | 0.902 ± 0.022 | 0.984 ± 0.021 |
| Table 5 | Large-loudspeaker ranges only | 0.739 ± 0.015 | 0.960 ± 0.007 | 0.999 ± 0.000 | 0.934 ± 0.015 |
| Table 5 | Full RLS, half worst-case | 0.402 ± 0.039 | 0.926 ± 0.035 | 0.973 ± 0.040 | 0.940 ± 0.026 |
| Table 5 | Wider: bass to 40 Hz, treble rise | 0.467 ± 0.048 | 0.951 ± 0.022 | 0.975 ± 0.020 | 0.986 ± 0.010 |
| Table 5 | Wider + far-field room | 0.485 ± 0.028 | 0.964 ± 0.012 | 0.946 ± 0.026 | 0.993 ± 0.005 |
| Table 5 | 2019 PA + RawBoost augmentation | 0.761 ± 0.107 | 0.815 ± 0.010 | 0.975 ± 0.004 | 0.972 ± 0.009 |
| Table 5 | 2019 PA + RLS (added) | 0.856 ± 0.082 | 0.970 ± 0.015 | 0.894 ± 0.016 | 0.859 ± 0.015 |
| Table 5 | ReMASC Core + RLS (added) | 0.339 ± 0.040 | 0.414 ± 0.042 | 0.787 ± 0.013 | 0.831 ± 0.016 |
| Table 5 | Simulation only from ReMASC Core genuine clips | 0.456 ± 0.024 | 0.826 ± 0.006 | 0.855 ± 0.011 | 0.965 ± 0.006 |
