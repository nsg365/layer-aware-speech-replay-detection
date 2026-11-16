# Review round 2, Parts B and E (2026-11-16; analyses from existing scores, no training)

## B1. Per-playback-group results for the single-device ReMASC detectors (`revision2/b1/paired.md`)
Only the seed-0 checkpoint of each device survives on the server (no `_seed1/_seed2` files; the stored args
confirm seed 0, 1,300 clips per class, final epoch), so B1 is **one seed per device**. Scored on 2017 V2 Eval with
log-odds; three of the four EERs match the ablation record exactly (42.91, 26.67, 21.03), the iPod detector gives
38.14 against 40.05 recorded (the record used probability scores, which tie at saturation).

EER (%) per 2017 V2 playback-device group (all genuine clips against that group's replays):

| Training | all | Studio monitors | PC speakers | Laptop/tablet/phone | Headphones | Line out |
|---|---|---|---|---|---|---|
| ReMASC headphones only | 42.9 | 53.8 | 39.4 | 29.3 | 55.9 | 50.3 |
| ReMASC iPod only | 38.1 | 51.2 | 37.4 | **8.2** | 60.9 | 50.8 |
| ReMASC SRS-X11 only | 26.7 | 25.4 | **2.9** | 27.7 | 44.1 | 46.6 |
| ReMASC SRS-X5 only | 21.0 | **17.0** | 7.5 | 24.0 | 40.2 | 37.6 |
| RLS, small-loudspeaker ranges | 29.9 | 47.9 | 7.0 | **5.4** | 36.7 | 53.3 |
| RLS, large-loudspeaker ranges | 29.5 | 18.7 | 21.0 | 38.5 | 34.4 | 36.3 |
| Full RLS | 15.4 | 15.9 | 8.3 | 10.7 | 25.7 | 42.1 |

Answer to the reviewer's question: **iPod-only training does not fail on phone/laptop speaker replays.** It gives
8.2 % on that group, not significantly different from small-loudspeaker RLS (5.4 %; +2.8 pp, CI [−2.7, +7.8]).
Its poor overall result (38 %) comes from the other groups: studio monitors (51 %), PC speakers (37 %) and
headphones (61 %). The Sony loudspeakers show the mirror image: 3–7 % on PC speakers and 17–25 % on monitors but
24–28 % on phone/laptop speakers. So each training device catches the real devices that resemble it and misses
the rest, exactly the pattern of the small/large RLS variants (P4); the Sony detectors do better overall only
because 2017 V2 Eval has more monitor and PC-speaker replays (6,249) than phone/laptop ones (4,428). Headphone-only
training catches nothing (29–56 % everywhere). Full RLS is the only single configuration that covers monitors, PC
and phone speakers together. This replaces "real loudspeakers drive transfer" with the scoped statement in D3:
transfer follows the match between training and test playback devices; with one seed per single-device detector
the group-level intervals are wide and are given in the table.

## B2. Matched operating points (`revision2/b2/B2.md`, `sweep_2017.png`)
CM threshold = the score below which 10 % (resp. 5 %) of 2017 V2 **Dev genuine clips** fall (Dev has no ASV
trials, so its genuine clips stand in for target trials); ASV threshold from held-out ReMASC speakers; 3 seeds.
Real users / impostors / replays accepted (%):

| 2017 V2 Eval | Dev 90 % pass | Dev 95 % pass | Dev EER point (paper) |
|---|---|---|---|
| 2019 PA | 83.9 / 1.4 / 59.3 | 92.8 / 1.6 / 74.1 | 47.9 / 0.8 / 16.7 |
| 2017 V2 train | 90.1 / 1.6 / 34.0 | 94.9 / 1.6 / 41.9 | 80.7 / 1.5 / 24.2 |
| ReMASC Core | 91.0 / 1.6 / 20.4 | 96.3 / 1.7 / 29.9 | 75.7 / 1.3 / 10.2 |
| RLS (simulation only) | 94.7 / 1.7 / 29.2 | 96.9 / 1.7 / 37.3 | 85.8 / 1.6 / 15.4 |

Reading: at the Dev-90 % point the three transferring detectors keep 90–95 % of real users; ReMASC lets 20 % of
replays through, RLS 29 %, 2017 V2 train 34 %, 2019 PA 59 %. The sweep (figure) shows the RLS and ReMASC curves
nearly coincide over the whole range on 2017 V2 Eval, the 2017 V2 train curve lies above them, and 2019 PA far
above; the "RLS accepts the most real users" effect of the paper's Dev-EER thresholds was an artefact of where the
EER point of each detector falls, as suspected. On ReMASC Eval and 2021 PA the Dev-90 % thresholds still give
operating points that differ widely between detectors (ReMASC Eval real users 32–84 %; real 2021 PA 43–69 %),
so Section 7 should present 2017 V2 Eval at the matched Dev-90 % point and the other corpora with both columns.

## B3. ReMASC Eval with and without the TTS speaker's replays (`revision2/b3/remasc_tts.md`)
All 42 rows of Tables 3 and 5. Removing the TTS speaker (8,856 of 14,162 replays) lowers most EERs by 1–11 pp and
changes no ranking among the main rows (ECAPA ReMASC Core 14.47 → 8.72; RLS 34.51 → 32.80; 2019 PA ref 37.58 →
34.50). Rows that get **worse** without TTS, i.e. part of their ReMASC result came from the TTS replays: second-hop
control 40.81 → 46.07, RLS from ReMASC genuine 33.08 → 40.78, large-loudspeaker ranges 35.44 → 39.37, GMM
ReMASC 3k 29.65 → 30.68, 2017 train+dev 35.18 → 36.00. These are the rows the text must not credit for ReMASC.

## B4. min t-DCF (`revision2/b4/tdcf.md`)
All 42 rows, mean ± sd over seeds. Headline values unchanged from Step 1b: ReMASC Core 0.369 (2017), 0.426 (ReMASC);
RLS 0.413 / 0.969 / 0.967 / 0.920; 2017 train+dev 0.292 on 2017; every non-ReMASC-trained row ≥ 0.91 on ReMASC
Eval and ≥ 0.89 on real 2021 PA except 2019 PA + RawBoost (0.815 ReMASC) and RLS from ReMASC genuine (0.826 / 0.855).

## B5. Figure (`revision2/b5/rls_responses_ranges.{pdf,png}`)
50 random RLS loudspeakers, the five estimated ReMASC device responses (method in PART_A A3), and the bass cut-off
ranges of the default, small and large variants marked. The headphones and iPod rise by 5–10 dB above 3 kHz and no
ReMASC device shows the roll-off below 200 Hz that most RLS loudspeakers have.

## E1. Compile
No TeX on this machine (no brew/pdflatex/tectonic). Needs the Overleaf log: in Overleaf, Logs and output files →
"Raw logs", copy the whole log here. The static checks below cover what can be checked without it.

## E2 / E6. Static source checks (`revision2/e2/findings.md`)
Labels: 9 labels, no duplicates; every \ref resolves and points to the right float type ("Table~\ref{tab:…}",
"Figure~\ref{fig:…}", "Section~\ref{sec:…}"); every \cite key is in refs.bib (34 entries). No multiplication without
\times (one 2 \times 3 in Sec. 3, written with \times). No stray '~'. No doubled words. Parentheses, brackets and $
balance on every line. The one dagger mark has its footnote line. Decimal precision is consistent within every
table column. Hyphen check: one hit, `\cmidrule(lr){4-7}`, a false positive. Anonymity: no author, institution,
e-mail, user name or path string in the source; acknowledgements commented out; author block "Anonymous Authors".
PDF metadata is set by Overleaf (E6, after D).

## E3 / E4. Confirmed in the source, to be fixed in Part D with diffs
E3: textual citations "Neri and Virtanen \cite{…}", "Go et al.\ \cite{…}", "Chettri et al.\ \cite{…}" (×3) appear;
apalike.sty has no \citeauthor, so the sentences will be rephrased around parenthetical citations.
E4: Table 5 "Reference: 2019 PA (real replays of the corpus)" — wrong, they are simulated; Table 3 bold 25.74 (ReMASC
Core) with 25.70 (ReMASC 3k) above it; Table 6 recorder rows "(9 devices)" / "(9)" vs codes elsewhere; Sec. 4 text
cites a 2021 PA result of the silence-matched models (−5.1 pp) that is in no table (Table 2 has no 2021 column);
Table 7 caption defines "2017" and "ReM." but not "ASV"; Figure 1's dashed "2017 V2 train" line is 21.54 % (the
original 90k model, Table 3) while the text treats the 360k model (19.48 %) as the fair reference → both lines.

## E5. Number audit (`revision2/e5/audit.md`)
333 numbers in the prose; 326 match a table cell or a result record at the paper's rounding. The 7 unmatched are
not results: "about 90,000" examples (record: 90,240), 432 CQT bins and 200/250/300 Hz range constants (configs),
135 ablation runs (55 + 80 in the record). No rounding disagreement found. Name variants: "2017 V2" (70) vs
"ASVspoof 2017 V2" (6, first mentions) is fine; "iPod" (2) vs "iPod Touch" (1) and "ASVspoof 2017/2019/2021"
without V2/PA (once each, related work) will be unified in D.
