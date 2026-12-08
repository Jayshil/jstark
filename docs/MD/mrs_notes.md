# jstark MIRI MRS time series: development notes

Started 2026-12-06. The record of what was discussed, decided, implemented
and measured while adding MIRI MRS (integral-field) time-series support to
jstark, for anyone continuing the work, including future work sessions.
The plan: `/Volumes/Jayshil SSD/JWST/hd189/MRS/MRS_plan.md`. The other
stages are described in `detector_processing_notes.md`,
`extraction_notes.md` and `fitting_notes.md`.

---

## 0. Morning summary (night of 2026-12-06/07)

**Status:** V1 (band A) is done end to end: Stage 1 to transit spectra for
all four channels. As agreed, this is the stop for your review before V2 /
V3. Overnight, V2 and V3 went through Stage 1 + Stage 2 + cleaning only
(no science extraction or fits); their status is at the end of this
section.

**What was done overnight**
- Phase 3 (group-level slice sums, Deming et al. 2024), ch1 and ch2, all
  segments: they do not beat the rateints (section 7).
- Phase 5: joint white-light NUTS fit of the four channels and a 50-bin
  spectroscopic fit, 4.9-21 um (section 8).
- Aperture test: half-width 2 instead of 4 is quieter in ch1-3 (section 9).
  The white-light and spectroscopic fits were redone with it.
- Star-free background (`star_frac`): no effect on the bin depths; not
  needed (section 9).
- Found that the PSF of the brightest slice narrows in transit
  (brighter-fatter-like). A transit-free PSF-width regressor (`dsfast`) cuts
  the white-light jitter by 19-26% in ch1, ch2 and ch4 with unchanged depths
  (section 10).
- V2 and V3 reduced (Stage 1 + 2 + cleaning). The geometry checks led to a
  fix of the slice selection for V3 ch4 (`max_dist`, with a test).
- A bug in my quick least-squares helper (fits with the geometry fixed did
  not converge) inflated the earlier bin-level noise numbers. It is fixed,
  every comparison was rerun, and the notes are corrected (section 5 note).
  The jstark fits were never affected.

**Key numbers (V1, half-width 2)**
- White light (NUTS, 4 channels jointly): a/R* 8.911 +/- 0.018, b 0.6643 +/-
  0.0021, t0 2460058.825263 BJD_TDB.
- Depths: ch1 23,953 +/- 80, ch2 24,024 +/- 66, ch3 23,750 +/- 50, ch4
  23,803 +/- 265 ppm.
- Jitter: 143 / 191 / 201 / 1,375 ppm per 86-s integration (photon 55 /
  70 / 95 / 446); with `dsfast` 116 / 141 / 201 / 1,077 ppm and depths 23,938
  +/- 75, 24,046 +/- 67, 23,761 +/- 56, 23,748 +/- 211 ppm.
- Spectrum: ch1 flat at ~24,000 ppm; ch2 falls from 24,400 ppm (7.5 um) to
  23,800 ppm (8.7 um); ch3 sits at 23,550-23,950 ppm and rises to ~24,100 ppm
  at 13.3 um; ch4 is noisy.
- Bin errors: ~100 ppm at R ~ 100 (ch1-2), ~115 ppm at R ~ 75 (ch3), ~500
  ppm at R ~ 35 (ch4).
- Plots: `Outputs/V1/phase5/spec_v1_ap2/spectrum.png` (spectrum, hw 4 and
  hw 2); `Outputs/V1/phase5/white_all_nuts_ap2_ds/phase_folded.png` and
  `allan.png` (best white-light fit, jstark plots).

**Decisions for you**
1. **Phase 3:** keep the rateints-based optimal extraction and add no
   group-level code. *Recommended.* Group end-point sums equal the rateints
   in the bins and come out 60-85 ppm shallower; the Deming polynomial is
   22-24% noisier.
2. **MIRI/MRS default `aperture=2.`** (currently 4). *Recommended.*
   - Channels 1-3: white light 11-20% quieter, bins 7-13%, jitter
     -16 to -24%; channel 4 is neutral.
   - Caveat: the ch1 depth is ~25-60 ppm lower at half-width 2, depending
     on the fit (open; see section 9).
3. **`star_frac` background:** keep the default `None`. *Recommended.*
4. **Slice threshold:** keep `slice_frac=0.03`. *Recommended.* More slices
   were noisier in Phase 2.
5. **Transit-free PSF-width regressor (`dsfast`, section 10):** white-light
   jitter -19% (ch1), -26% (ch2), -22% (ch4); depths unchanged. Add it to
   jstark's fitting stage for MRS? *Recommended*, as an option.
6. **V2 / V3:** go ahead with extraction and fits using the settings above?
   Both are reduced and ready; `scripts/run_extract_fit.sh V2` (and `V3`)
   does extraction (half-width 2), white-light and spectroscopic fits (the
   V3 ch4 slice selection was fixed overnight, see below).

**Open issues**
- The PSF of the brightest slice narrows in transit (ch1 57 sigma): a
  brighter-fatter-like effect (section 10). It does not bias the depths
  (box = optimal), but it rules out a plain `ds` regressor.
- The white light is still 2.8-4.1x photon noise in ch1-3 (common mode;
  ~2.1x in ch1-2 with `dsfast`). It comes from pointing / PSF-wing light and is already present within single
  2.8-s group differences. Slice-ratio and dy regressors remove only part of
  it.
- Does the ch1 depth depend on the aperture (section 9)?
- Is the ch2 slope and ch3 level real? To compare with V2 / V3, which
  overlap in wavelength between bands, and with published mid-IR transit
  depths (Spitzer 5.8 / 8 / 24 um; a JWST MIRI LRS *transmission* spectrum
  of HD 189733 b was not found in a quick search; the MIRI LRS 5-12 um paper,
  arXiv:2409.11395, is the dayside emission spectrum).
- ch4: one bin at 20.1 um is +2,300 ppm.

**Uncommitted jstark changes** (91 tests of extraction / products / fitting
/ MRS pass, plus the new IFU test): reduction (MRS maps, `instruments.py`,
`io.py`, `stage2.py`, `masks.py`, `cleaning.py`), extraction (`ifu.py` incl. the
overnight `max_dist` fix, MRS mode in `extractor.py` / `config.py`), fitting (`from_spectra` slice sum),
tests (`test_extraction_mrs.py`, `test_reduction_mrs.py`), docs. Not
committed, as agreed.

**V2 / V3 reduction (Stage 1 + Stage 2 + cleaning only):**
- V2 MIRIFUSHORT: Stage 1 + Stage 2 + cleaning of all 15 segments, 28 min,
  memory >= 75% free. Geometry check only (no products): band B star at
  ch1 (alpha, beta) = (-0.08", -0.11"), its light split between slices 110
  (48%) and 111 (37%), i.e. close to a slice edge, unlike V1; ch2 (+0.09",
  -0.58"), 207 (65%) + 206 / 208 / 205. Both with 4 slices above 3%. Expect
  stronger slice-to-slice pointing exchange in V2 ch1.
- V2 MIRIFULONG: done, 28 min. ch3 (+0.72", -0.27"), 308 (59%) + 307 /
  309 / 306; ch4 (-0.62", -0.54"), 406 (53%) + 405 / 404 / 407.
- V3 MIRIFUSHORT (band C): done, 27 min. ch1 (+0.02", +0.19"), 112 (58%) +
  113 / 111 / 110 / 114 (5 slices above 3%); ch2 (-0.00", -0.48"), 207
  (51%) + 208 (31%) / 206 / 209.
- V3 MIRIFULONG: done, 27 min. ch3 (+0.64", -0.22"), 308 (56%) + 307 /
  309 / 310 / 306. **ch4 (band C, ~24-28 um) needs attention:** 10 slices
  pass the 3% cut, including slices far from the star (412, 409, 411, 403,
  402); the brightest holds only 33%. The star is faint against the
  thermal background there, so the per-slice light fractions are noisy
  (V1 ch4: 4 slices, 97% of the light). **Fixed (2026-12-07, ~04:25):**
  `ifu_star_position(..., max_dist=1.5)` gives no light to slices whose
  centre is more than 1.5 FWHM from beta* (also removes their noise from
  the total). The selected slices are unchanged for every other visit /
  channel (checked: V1-V3, ch1-4; 2.0 FWHM still let 403 into V3 ch4); V3
  ch4 now 406, 405, 404, 407, 408. alpha*, beta* unchanged, so the V1
  products stay valid. New test `test_star_position_max_dist`.
- All of V2 and V3 reduced (4 x ~27 min, memory never below 74% free); no
  science extraction or fits, waiting for your review.
- Code test on bands B and C (`scripts/test_bands_seg1.py`, segment 1 only,
  hw 2, into `Outputs/<visit>/test_seg1`, not products): extraction runs
  for all 8 channels (44-73 s each). V2: 1B 5.65-6.64, 2B 8.66-10.14, 3B
  13.33-15.58, 4B 20.68-24.49 um; V3: 1C 6.52-7.66, 2C 10.00-11.71, 3C
  15.40-17.99, 4C 24.18-27.77 um. Warnings: the exposure-start PSF-break
  warning in ch1 (as in V1) and numpy all-NaN medians (harmless). Raw
  segment-1 white-light p2p (ramp included, no detrending) 4-6x photon in
  ch1-3, 3-6x in ch4.

---

## 1. Decisions agreed with the user (2026-12-06)

- Test data: HD 189733 b, GO 1633 (PI Deming), visit **V1** (band SHORT)
  first, end to end with transit fits, then stop for review before V2 / V3.
- **Extraction on the 2D detector slices**, each (channel, slice) treated
  like an order; no cube building in the main path.
- **Group-level slice sums** (Deming et al. 2024) as an experiment in
  Phase 3; the default only if they beat extraction from the rateints.
- **Fringes:** measure their time variability first; correct only if they
  vary.
- Scripts in `/Volumes/Jayshil SSD/JWST/hd189/MRS/scripts`, products in
  `/Volumes/Jayshil SSD/JWST/hd189/MRS/Outputs/V1/<detector>/`.
- Reference: Deming et al. 2024, PASP 136, 084402 (arXiv:2407.15937): R CMa
  eclipse with MRS grating A; detector-slice extraction, group-level sums
  against charge migration, custom fringe fit; HD 189733 b V1 used only for
  jump statistics.

## 2. The data

| Visit | Date | Band | MIRIFUSHORT | MIRIFULONG |
| --- | --- | --- | --- | --- |
| V3 | 2022-08-23 | LONG (C) | 1C, 2C | 3C, 4C |
| V1 | 2023-04-24 | SHORT (A) | 1A 4.89-5.75, 2A 7.50-8.78 um | 3A 11.54-13.48, 4A 17.70-20.96 um |
| V2 | 2023-05-31 | MEDIUM (B) | 1B, 2B | 3B, 4B |

FULL frame 1032 x 1024, FASTR1, 30 groups, 257 integrations of 86 s
(6.1 h), 15 segments of 18 integrations, 1.4 GB per uncal segment. A
`MIR_TACQ` image (`02101`, NINTS = 1) sits next to each exposure.

## 3. Phase 0: geometry (V1, one integration of segment 1)

Scripts `hd189/MRS/scripts/phase0_*.py`; output `Outputs/V1/phase0/`.

- **WCS:** `assign_wcs` works for MRS in jwst 3.0.0; the transform
  `detector -> alpha_beta` gives (alpha, beta, lambda). It is defined only
  on **plane 7** of the CRDS `regions` file (the inner part of each slice;
  the outer 2-3 px of every slice are NaN). Plane 0 is the full footprint.
  Values are `100 * channel + slice`; negative values occur only in the
  first and last ~130 rows (the WCS is defined there too).
- **Slices on the detector are interleaved:** neighbours on the sky are far
  apart on the detector (ch1: slice 111 at columns 18-39, 112 at 456-476),
  and the detector order is 111, 121, 110, 120, 109, ... **Channel-1 slices
  touch, with no gap**; channels 2-4 have 3-7 px gaps. The gaps are not
  flagged in the DQ (`NON_SCIENCE` is never set), so the slice map must be
  used.
- **Slice widths** (footprint, one row): ch1 ~22 px, ch2 ~24, ch3 ~27,
  ch4 ~31. Pixel scale along alpha ~0.2" (ch1).
- **Star position:** alpha ~ 0 (slice centre). Flux fractions per slice:
  ch1 111 0.49, 112 0.13, 110 0.09, 113 / 109 ~0.03; ch2 208 0.52, 209 0.10,
  207 0.10; ch3 308 0.34, 309 0.20 (the star falls between them); ch4 405 /
  406 barely above the other slices.
- **The trace curves by 3-20 px along each slice** over the 1024 rows, so all
  sub-pixel phases are sampled (good for the spline PSF). The profile is
  undersampled: ~2 px above half maximum in ch1-ch3, ~3 in ch4.
- **Brightness:** ch1 peak pixel ~1670 DN/group, i.e. ~47,000 DN above the
  bias by the end of the 30-group ramp (raw saturation ~55,000 DN): the
  core saturates late in the ramp. ~3,300 pixels gain > 20,000 DN on
  MIRIFUSHORT.
- **Star / background (summed over the star's slices):** ch1 20-22, ch2
  14-18, ch3 7-13, **ch4 0.6-1.2**. Background ~1.6-2.7 DN/group/px in all
  channels; in ch4 the thermal background equals the star.
- **Official TSO recipe** for MIR_MRS (CRDS
  `jwst_miri_pars-detector1pipeline_0012`, TSOVISIT): emicorr, reset,
  lastframe on; rscd, refpix, persistence, ipc off; jump on (jstark uses
  `temporal_jump`). Identical to jstark's MIRI recipe.

## 4. Phase 1: Stage 1, Stage 2, cleaning

**Implemented (2026-12-06).**
- `instruments.py`: mode `MIRI/MRS` (EXP_TYPE `MIR_MRS`), dispersion along
  y (axis 0), the MIRI recipe.
- `io.select_exposure`: warns when several exposures have the most
  integrations (the two MRS detectors; NRS1 / NRS2): pass `exposure=`.
- `stage2.py`: `_miri_mrs_maps` writes `WAVELENGTH`, `ALPHA`, `BETA` and
  `SLICE` (int16, plane 0 of the regions file) plus header `CHANNEL` /
  `BAND`. Wavelength and alpha are extended from the WCS footprint (plane 7)
  to the full slice row by row (linear in x); beta is the slice's median.
- `masks.build_trace_mask_slices`: the threshold mask per channel, inside
  the slices only (a row-wide threshold takes the bright channel-4
  background for source).
- `cleaning.py`: the extra maps (`SLICE`, `ALPHA`, `BETA`) travel from the
  wavelength file into `<exposure>_cleaninfo.fits` (`ExposureCleaner.maps`),
  and `compute_global` uses the slice-aware masks. `CHANNEL` and `BAND` are
  kept in the header.
- Tests: `jstark/tests/test_reduction_mrs.py` (5 tests).

**Environment note.** The jstark copy in `site-packages` is older than the
repository (no `jaxfit`, older reduction code) and is not a pip install.
Scripts are run with `PYTHONPATH=/Volumes/Jayshil SSD/Codes/jstark`.

**Phase 1 results, segment 1 (2026-12-07).** CRDS context `jwst_1639.pmap`
(the server was down for hours; files fetched by `scripts/prefetch_crds.py`
with resumable `curl`, then Stage 1 runs offline from the cache).

| | MIRIFUSHORT | MIRIFULONG |
| --- | --- | --- |
| Stage 1, 1 segment (18 ints) | 99 s, peak RSS 12.4 GB | 99 s (+ 3.5 min saturation pre-pass), 11.0 GB |
| `temporal_jump` | 0.60% of pixels per integration | 0.57% |
| bad pixels (DQ / hot-noisy) | 19,508 / 8,389 | 12,108 / 4,669 |
| trace mask | 34.1% of pixels (39% of slice pixels) | 19.3% (26%) |
| transient flags per integration | 6,862 | 5,567 |

- Saturation map from all 15 segments: only 3 pixels saturate (groups 8,
  11, 15) on MIRIFUSHORT.
- **Integration 0 is offset** on MIRIFUSHORT: every pixel is low by
  ~0.13 DN/s at faint levels and ~1.3% at bright ones (the known MIRI
  first-integration effect), so cleaning flags 27,630 pixels in it (87%
  negative). It is also 1.2% low in the extracted white light (below):
  drop it in the fits.
- **The other transient flags** (~5,000 per integration on both detectors) are
  90% positive single-integration outliers at a median 7 sigma, on pixels
  *not* flagged as jumps (3% overlap), mostly faint: cosmic-ray hits below
  the jump threshold, plausible for 86-s full-frame integrations (the jump
  rate itself is 0.6% of pixels per integration). No pixel is flagged in 9
  or more of the 18 integrations. 14-27% fall in the inter-slice gaps,
  which no extraction uses. Not changed.

## 5. Phase 2: extraction on the detector slices

**Implemented (2026-12-07).**
- `SpectralExtractor(info, channel=n)` (MIRI/MRS): one extractor per IFU
  channel. `_setup_ifu` reads the `SLICE` / `ALPHA` / `BETA` maps (from the
  cleaning info file), sets every pixel outside the channel's slices bad
  (gaps, the other channel), locates the star (`ifu.ifu_star_position`:
  per-slice background beyond 3 FWHM along the slice, light within 2 FWHM;
  alpha* light-weighted in the brightest slice, beta* over it and its two
  sky neighbours) and takes as orders the slices with at least `slice_frac`
  (default 3%) of the light, brightest first. Products go to
  `<outdir>/ch<n>/` (the two channels of one exposure would share file names).
- **Slices are independent orders:** `config.INDEPENDENT_ORDERS = {'MIRI/MRS'}`
  and `SpectralExtractor.joint_orders` (False for them) replace every
  `len(self.orders) > 1` test, so the SOSS decontamination / joint
  extraction is never used.
- **Trace:** `trace reference='alpha'`: in each slice, the row where
  `alpha = alpha*` (interpolated in the Stage 2 map) is the reference, and
  `trace_from_reference` fits a quadratic correction to the data (no "other
  orders" to stay clear of).
- **Background:** every channel pixel farther than `inner` = 3.5 FWHM on the
  sky (`sqrt((alpha-alpha*)^2 + (beta-beta*)^2)`, FWHM = 0.033 lambda +
  0.106") from the star; median per spectral pixel (detector row) over the
  channel's slices.
- Defaults (`config.MODE_DEFAULTS['MIRI/MRS']`): trace halfwidth 3, ref_order
  2; background inner 3.5 (FWHM units), min_pixels 10; PSF halfwidth 6,
  oversample 2, knot_col 20; aperture 4.
- `Spectra.white_light` / `bin`: `order` may be one order, a list or
  `'all'`; for MIRI/MRS the default is the sum of all slices. With several
  orders the bins are in wavelength (``edges`` or ``nbins`` equal-width bins
  over the range common to the slices), each summing every slice's columns.
- Tests: `jstark/tests/test_extraction_mrs.py` (3 tests: star position and
  slice choice, alpha traces and background region, extraction with
  anti-correlated slice jitter and a transit, summed and binned).

**First test, MIRIFUSHORT channel 1, segment 1 (18 integrations).**
- Star at alpha* = +0.001", beta* = +0.012" (centred). Light per slice
  (2-FWHM core): 111 0.673, 112 0.151, 110 0.090, 113 0.028, 109 0.022,
  108 / 114 0.007. Default orders [111, 112, 110] (0.91).
- Alpha-map traces need corrections below 0.02 px; centroid rms about the
  fit 0.03-0.05 px. The trace is >= 9.4 px from a slice edge, so the 6-px
  PSF windows stay inside the slices.
- PSF fit 7 s, extraction 2 s per segment. PSF reduced chi2: 111 **12.3**,
  112 2.8, 110 1.6 (the brightest, undersampled slice is poorly described;
  box and optimal agree, see below).
- **The summed white light is smooth** (ramp: -11.6 ppt in integration 0,
  then -2.9, -1.9, ... +0.5 ppt), while single slices jump by up to +/-10
  ppt, anti-correlated between 112 and 110 (beta pointing jitter moves light
  between neighbouring slices). Scatter after a cubic in time (integrations
  2-17): slices 111 / 112 / 110: 520 / 4,900 / 4,600 ppm (expected 61 /
  129 / 168); **sum of 3 slices 100 ppm, 5 slices 90 ppm, expected 52**;
  optimal = box. 20 wavelength bins: median 1.5x the expected noise.
- The automatic PSF-break warning fires (order 111, `ds` step at integration
  5): it is the exposure-start ramp, not a tilt event; no breaks used.

**Full exposure (257 integrations), all four channels (2026-12-07).**
Stage 1 + Stage 2 + cleaning of all 15 segments: 23 min per detector
(86 s per segment, peak RSS ~12 GB, >= 74% memory free); ~4,800
transient flags per integration (steady). Extraction (default 3% slices) in
~70 s per channel. Scripts `scripts/run_all_v1.sh`, `run_phase2.sh`,
`phase2_extract.py`, `phase2_analyse.py` (quick batman least-squares fit,
first integration dropped, exponential ramp + slope).

| Channel | star (alpha*, beta*) | slices (light) | Rp/R* | white-light residual / expected | + slice-ratio regressors (lin + quad) | 20 bins / expected (corrected) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (4.9-5.75 um) | +0.00", +0.01" | 111, 112, 110 (0.91) | 0.1554 | 182 / 52 ppm (3.5x) | 173 (3.3x) | 1.7x |
| 2 (7.5-8.8 um) | +0.04", -0.28" | 208, 209, 207 (0.93) | 0.1552 | 292 / 67 (4.3x) | 210 (3.1x) | 1.9x |
| 3 (11.5-13.5 um) | +0.72", -0.09" | 308, 309, 307, 310 (0.97) | 0.1542 | 454 / 91 (5.0x) | 259 (2.9x) | 2.3x |
| 4 (17.7-21.0 um) | -0.75", -0.57" | 406, 405, 407, 404 (0.97) | 0.1541 | 1892 / 395 (4.8x) | 1554 (3.9x) | 2.7x |

**Correction (2026-12-07):** the bin column was first 2.7 / 3.4 / 3.3 /
2.9x; the quick fitter (`TransitFit.fit` in `phase2_analyse.py`) did not
converge with the geometry fixed (t0, a, inc have zero Jacobian columns,
which stalled `least_squares` with `x_scale='jac'`; the ramp came out wrong).
Fixed by optimising only the free parameters; white-light numbers (free
geometry) were not affected, nor were any jstark fits. All bin-level
quick-fit numbers below are from the corrected fitter.

a/R* 8.9, i 85.7 deg in every channel; ch1 depth flat (23,700-24,100 ppm in
20 bins). Optimal and box agree (box 1-15% noisier). The transit is clean:
the excess noise is white (binned rms x sqrt(N) grows only to 1.2-1.7 at 32
integrations).

**Bug found on the way:** `Spectra.times` came straight from the FITS table
(big-endian `>f8`); batman's C code read garbage times (the transit model
had 2 points in transit). `Spectra` now returns native float64 times.
(`LightCurves` already converted them.)

**Where the excess noise is (ch1 unless stated):**
- Per column the summed-slice spectra are at 1.14x the error; 50-column
  bins 1.67x (1.49x after dividing by the white light); white light 3.1x
  (out-of-transit p2p). The noise is correlated along the dispersion and
  mostly common to all wavelengths.
- **Not the detector:** "null apertures" (the same aperture in star-free
  slices, same background subtraction) scatter as independent pixels (36
  DN/s per 7,700 px; 12 together 139 vs 128 DN/s expected). The star's
  residual is 237 DN/s against 68 expected: the excess comes with the
  starlight.
- **Pointing across the slices:** the slices exchange ~1,500 DN/s per
  integration (ch1 slice residuals correlate -0.97 / +0.95: 112 against 111
  and 110); the sum cancels it to ~215 DN/s but not completely. Slice-ratio
  regressors (linear + quadratic) recover only part (table). Minimum-variance
  slice weights (cross-validated) help ch2-ch4 partly but not ch1 and give
  unphysical (negative) weights: not a simple per-slice response mismatch.
- **More slices or wider apertures are worse:** 5 slices (>= 1.5%): ch1 195,
  ch2 324 ppm. Box sums of the 3 slices vs half-width: 254 (hw 1), **155 (hw
  2)**, 169 (3), 184 (4), 216 (6), 264 (9), 303 ppm (whole slice). The outer
  rings carry ~1.5x their pixel noise.
- **Jumps:** the residual correlates with the number of jump-flagged pixels
  in the aperture (-0.47; ~64 per integration, the cosmic-ray rate), not
  with the detector-wide count (-0.1). Treating jump pixels as bad in the
  cleaning: 182 -> 179 ppm only.
- **Within integrations** (Phase 3 group sums, segment 1): the summed star
  flux per group difference scatters by 1,090 ppm against ~300 photon (after
  a per-group, per-row background; frame offsets are not removed otherwise,
  the reference-pixel step being skipped for MIRI TSO), and the two side
  slices fluctuate together (+0.83) at 2.8-s resolution. Mean group-difference
  shape: +92, +35, +12 ppt in the first three differences, then ~-6 ppt (reset
  anomaly / residual non-linearity; the same in every integration).

**First white-light transit fits (Phase 2 products, 2026-12-07).**
`scripts/phase5_white.py`: `LightCurves.from_spectra` (MIRI/MRS: all slices
summed on the brightest slice's wavelength grid, `Spectra.combine_orders`,
with the log slice ratios as regressors `ratio_<slice>`), first integration
dropped; shared orbit (P fixed), per channel Rp/R*, q1, q2, exponential
ramp, linear in time, dy and the slice ratios. **Joint fit of the four
channels with NUTS** (`numpyro-nuts`; conda env `jaxoplanet`, which has
jaxoplanet + juliet + jwst; the base env lacks jaxoplanet): 4 x 1000 draws in
329 s, R-hat 1.004, no divergences.

| Channel | depth (ppm) | jitter / p2p (ppm) |
| --- | --- | --- |
| 1 (4.9-5.75 um) | 24,033 +/- 80 | p2p 131 (err 52) |
| 2 (7.5-8.8 um) | 24,040 +/- 68 | 221 (67) |
| 3 (11.5-13.5 um) | 23,725 +/- 55 | 241 (91) |
| 4 (17.7-21.0 um) | 23,742 +/- 291 | 1,465 (392) |

a/R* = 8.917 +/- 0.021, b = 0.6639 +/- 0.0023, i = 85.730 deg; t0 =
2460058.825261 BJD_TDB. Channel 1 alone (dynesty): 24,014 +/- 96 ppm, same
geometry. Channel 3 is ~310 ppm shallower than 1-2 (> 3 sigma): real, or
dilution (the ch3A leak of ~6.1 um light, background containing starlight)
-- for Phase 4.

## 6. Phase 4 (first look): fringes

`scripts/phase4_fringes.py` on the full-exposure spectra of every slice:
residual spectra (each integration / (median spectrum x white light)), PCA
over time, periodograms of the components, band power at the fringe
periods (8-14 px, 100-300 px) against a noise band (2.5-4 px).
- **The ~10-px fringes are static.** Strong in the time-median spectrum
  (10-px band 79x the noise band in slice 111, 768x in 208), but their
  time variation is at the noise level in the bright slices (16-integration
  bins: 10-px band / noise 1.0-1.3). As agreed, no fringe correction.
- **The dominant time-variable spectral pattern is a 2-px alternation**
  (PC1 of the brightest slice: 28x a noise component in 111, 18x in 208,
  10x in 308), correlated with the along-slice position dy (|r| 0.4-0.5):
  pixel-phase (undersampling) structure that follows the trace, not fringes.
  It cancels in bins of an even number of columns.
- Smooth (100-300 px) time-variable shapes, mostly in the faint slices (ch3
  307/310 and ch4: 10-18x the noise band; bright slices 1.2-2x): chromatic
  pointing (the PSF width grows with wavelength) and/or background.

**Background with or without the star's slices** (`scripts/phase2_bkgtest.py`,
3-slice core sums): the default region (sky distance > 3.5 FWHM) keeps
pixels of the star's own slices far along the slice; they hold a little
starlight (ch1 0.443 vs 0.409 DN/s/px from star-free slices only; ch3 0.312
vs 0.308). Noise is the same either way. Depth: ch1 unchanged (Rp/R*
0.15529 vs 0.15523), **ch3 +60-120 ppm** with star-free slices (0.15404 ->
0.15444 at half-width 2): part of the ch3 deficit, not all of it. New
option `ex.set('background', star_frac=0.003)` (MIRI/MRS; default None =
sky-distance cut only) leaves out every slice with more than that fraction
of the light. To be decided with the spectroscopic fits.

## 7. Phase 3: group-level slice sums (Deming et al. 2024)

`scripts/phase3_groupsums.py` (Stage 1 to `temporal_jump` for every
segment, one job at a time, about 85-145 s per segment with bottleneck
medians and `CRDS_CONTEXT=jwst_1639.pmap`). For every star slice and detector
row, the pixels of the slice in that row (the whole slice width, static bad
pixels left out) are summed at group level: jump-flagged differences
replaced by the pixel's median difference in that integration, one group
range (0-28) for every pixel, so charge moving between pixels of a slice row
cancels. Three slopes of the same pixel sets, each with the same per-row
background (median of the background-region pixels) and the same temporal
cleaning (5 sigma, running median of 11):
- `end`: end-point slope of the summed ramp;
- `poly`: Deming et al. 2024, 4th-order polynomial fitted to the summed ramp;
- `rate`: the same pixels summed in the cleaned rateints (jwst OLS slopes).

`scripts/phase3_compare.py` (quick least-squares transit fits; first
integration dropped; spectroscopic bins with the `rate` geometry).

**Channel 1 (slices 111, 112, 110; all 15 segments):**

| Slope | white-light residual rms | depth (ppm) | 20 bins: rms / rate | depth - rate |
| --- | --- | --- | --- | --- |
| end | 272 ppm | 24,051 | 1.02 (0.95-1.19) | -84 (rms 40) |
| poly | 416 ppm | 23,974 | 1.22 (1.11-1.33) | -187 (rms 82) |
| rate | 288 ppm | 24,137 | 1 | 0 |

(Photon noise of these sums ~45 ppm; the Phase 2 optimal extraction of the
same three slices gives 182 ppm.)

`scripts/phase3_groupstart.py` (the summed, jump-repaired group differences
of the well-exposed rows): starting the end-point sum at difference k = 0,
1, 2, 3, 4, 6, 8 or 12 gives the same white-light residual, **255 ppm**
(photon 48-64 ppm); without the jump repair 1,155 ppm. The reset-anomaly
shape of the first differences is the same in every integration, so dropping
early groups gains nothing.

**Reading (ch1):**
- Group-level sums do not beat the rateints. The end-point sum is 6% better
  in the white light but 2% worse in the spectroscopic bins and 84 ppm
  shallower; the polynomial is worse everywhere (22% in the bins). Charge migration within a slice row is not
  what limits these light curves.
- Whole-slice sums of any kind (255-290 ppm) are worse than the optimal
  extraction of the slice cores (182 ppm; Phase 2: box half-width 2 is best,
  155 ppm). The excess grows with the pixels far from the trace, i.e. it is
  starlight moving in and out of the PSF wings (pointing), which group sums
  cannot fix.

**Channel 2 (slices 208, 209, 207; all 15 segments):**

| Slope | white-light residual rms | depth (ppm) | 20 bins: rms / rate | depth - rate |
| --- | --- | --- | --- | --- |
| end | 527 ppm | 24,003 | 1.03 (0.88-1.10) | -61 (rms 103) |
| poly | 766 ppm | 23,832 | 1.24 (1.07-1.37) | -224 (rms 133) |
| rate | 570 ppm | 24,078 | 1 | 0 |

(photon ~62 ppm; Phase 2 optimal extraction 292 ppm at half-width 4, 233
ppm at half-width 2.) Group start: 505-537 ppm for k = 0-8, 574 for k = 12;
without jump repair ~2,000 ppm. Per-difference scatter between
integrations 1,750-3,050 ppm against ~345 photon: the excess is already
there within single 2.8-s group differences.

- **Recommendation (both channels):** keep the rateints-based extraction
  (Phase 2) as the default; no group-level code in jstark. The end-point
  group sums equal the rateints in the bins (1.02-1.03x) and are shallower
  (-60 to -85 ppm); the Deming polynomial is worse in every respect.

## 8. Phase 5: spectroscopic fits (V1, all four channels; 2026-12-07)

`scripts/phase5_spec.py spec_v1` (conda env `jaxoplanet`, `numpyro-nuts`,
3 processes; 50 bins in 207 s). `SpectroscopicFit` on the four channel
datasets (Phase 2 optimal extraction, slices summed, integration 0
dropped); orbit and ramp time scales fixed to the joint white-light fit
(`white_all_nuts`, `channel_priors(fix=_PLANET_GEOMETRY + ('ramptau',))`);
per bin Rp/R*, q1, q2, offset, jitter, ramp amplitude, linear in time, dy and
the slice ratios. Equal-width bins: ch1 16 (0.054 um, R ~ 95), ch2 16 (0.080
um, R ~ 100), ch3 12 (0.16 um, R ~ 75), ch4 6 (0.55 um, R ~ 35). Products:
`Outputs/V1/phase5/spec_v1/{spectrum.ecsv, spectrum_diagnostics.ecsv,
spectrum.png}`.

| Channel | weighted mean depth (ppm) | chi2 / dof about the mean | depth error per bin | p2p / err per bin |
| --- | --- | --- | --- | --- |
| 1 | 24,009 +/- 26 | 29 / 15 | ~105 ppm | 1.3-1.9 |
| 2 | 24,073 +/- 27 | 69 / 15 | ~110 ppm | 1.5-1.9 |
| 3 | 23,751 +/- 38 | 25 / 11 | ~130 ppm | 1.5-2.3 |
| 4 | 23,712 +/- 204 | 14 / 5 | ~520 ppm | 2.5-3.1 |

- The bins are much closer to their errors than the white light (1.3-2x
  against 3-5x): the excess is mostly common mode, as found in Phase 2.
  Little red noise (beta at 16 integrations 0.8-1.8).
- **Channel 2 falls smoothly** from 24,400 ppm at 7.5 um to 23,750 at
  8.7 um, and channel 3 continues at that level (23,550-23,950, rising to
  ~24,100 at 13.3 um). The ch3 "deficit" of the white-light fits is
  therefore continuous with ch2, not a ch3 offset. The 12.2-um bins (ch3A
  leak of ~6.1-um second-order light) are not anomalous; the leak would in
  any case pull ch3 towards the 6-um depth (~24,000), i.e. deeper, not
  shallower. The star-free background (`star_frac`) would raise ch3 by 60-120
  ppm (section 6), which is less than the trend (and with the geometry fixed
  it changes nothing, section 9). To compare with V2 / V3 and published
  mid-IR transit depths.
- Channel 4 is noisy (sigma_w 2,000-4,000 ppm per integration; one bin at
  20.1 um is 2,300 ppm high, 3 sigma).

## 9. Extraction half-width (aperture) test (2026-12-07)

The Phase 2 box sums were quietest at half-width 2 (section 5), so the
real extraction (PSF-weighted optimal, the same 3 slices, everything else
default) was rerun with `ex.set('extract', aperture=2.)` and `3.`
(`scripts/run_aperture.sh`, `run_aperture_long.sh`; products in
`Outputs/V1/phase2_ap2`, `phase2_ap3`; the default `aperture=4.` products are
`Outputs/V1/phase2`). `scripts/phase2_apcompare.py`: white-light residual of
a quick transit fit and the absolute residual rms of 20 equal-width bins
(same edges, same geometry, integration 0 dropped).

Bin numbers from the corrected quick fitter (section 5 note; logs
`phase2_apcompare_ch<n>_v2.log`); 20 bins (ch4: 10).

| Channel | half-width | white-light residual (expected) | bins: rms / hw 2 | depth - hw 2 (ppm) |
| --- | --- | --- | --- | --- |
| 1 | 2 | **153** (55) ppm | 1 | 0 |
| 1 | 3 | 171 (52) | 1.03 | +3 (rms 50) |
| 1 | 4 (default) | 182 (52) | 1.07 | +24 (rms 65) |
| 2 | 2 | **233** (70) | 1 | 0 |
| 2 | 3 | 266 (68) | 1.06 | +2 (rms 27) |
| 2 | 4 (default) | 292 (67) | 1.13 | -11 (rms 44) |
| 3 | 2 | **393** (95) | 1 | 0 |
| 3 | 3 | 427 (92) | 1.06 | -7 (rms 44) |
| 3 | 4 (default) | 454 (91) | 1.12 | -25 (rms 70) |
| 4 | 2 | 1,830 (446) | 1 | 0 |
| 4 | 3 | 1,848 (408) | 1.00 | -151 (rms 294) |
| 4 | 4 (default) | 1,892 (395) | 1.03 | -196 (rms 413) |

With slice-ratio regressors, half-width 2: ch1 153, ch2 204 ppm (default:
177, 236). The narrower window loses a little photon signal (expected
noise +5%) but removes more of the pointing-driven excess in the PSF wings:
**white light 11-20% and bins 7-13% quieter in channels 1-3**; channel 4
does not care (its noise is not the pointing excess). Bin depths agree
within their scatter. **Proposal: MIRI/MRS default `aperture=2.`** (to be
decided; with ~1.4-2.7 px FWHM this is ~1-1.5 FWHM on each side). Half-width
1 (box, section 5) was worse.

**Fits with half-width 2** (`phase5_white.py white_all_nuts_ap2 ... phase2_ap2`,
`phase5_spec.py spec_v1_ap2 white_all_nuts_ap2 numpyro-nuts 3 16,16,12,6
phase2_ap2`; comparison `scripts/phase5_speccompare.py`, plot
`Outputs/V1/phase5/spec_v1_ap2/spectrum.png` with both).
- White light (NUTS 4 x 1000, 331 s, R-hat 1.004, 0 divergences): jitter
  ch1 171 -> **143**, ch2 228 -> **191**, ch3 265 -> **201**, ch4 1,555 ->
  **1,375** ppm. Geometry unchanged: a/R* 8.911 +/- 0.018, b 0.6643 +/-
  0.0021, t0 2460058.825263. Depths ch1 23,953 +/- 80, ch2 24,024 +/- 66, ch3
  23,750 +/- 50, ch4 23,803 +/- 265 ppm.
- Spectroscopic bins: p2p / err falls in 48 of 50 bins (ch1 1.18-1.63, ch2
  1.30-1.67, ch3 1.42-2.09); depth errors 3-11% smaller (ch3 the most).
  Same spectrum: hw 2 - hw 4 per bin ch1 -62 (rms 54), ch2 -9 (37), ch3 +6
  (47), ch4 +84 (197) ppm. The ch1 offset (-62 ppm, negative in 15 of 16
  bins) is ~2 sigma of the mean; why the narrow window would give a smaller
  ch1 depth is not understood yet. Quick least-squares fits of the same 16
  bins (`scripts/phase5_regtest.py`, geometry fixed): hw 2 - hw 4 = -37 ppm
  (rms 68) without regressors, -55 (rms 56) with dy + slice ratios. So it is
  there without the regressors too: a real aperture dependence of the ch1
  depth at the ~40-60 ppm level. Starlight in the background region cannot
  do it (it transits too, so subtracting it does not change the depth); an
  additive non-transiting error (background over-subtracted by a constant
  per pixel) would make the wider window deeper, as seen. A direct test,
  regressing the hw-4 bin light curves on the hw-2 ones (F4 = k F2 + c,
  `scripts/phase2_additive.py`), is inconclusive: c/F scatters by several
  per mil between bins and predicts -13 ppm for ch1 (the wrong sign). Open.

**Star-free background at half-width 2** (`scripts/run_starfrac.sh`:
`star_frac=0.003`, products `Outputs/V1/phase2_ap2_sf`, compared with
`phase2_ap2`): ch1-3 noise unchanged (bins 1.00x); bin depths with the
geometry fixed unchanged (ch1 0, ch2 -1, ch3 +14 ppm, rms 11-38). Only the
white-light fits with free geometry move (ch3 +97 ppm, through a/R* and i),
which is how the +60-120 ppm of section 6 arose. Channel 4 is worse with it
(bins 1.11x; too few star-free background pixels). **Conclusion: the
background choice does not explain the ch3 depths; keep `star_frac=None`.**

## 10. The PSF width narrows in transit; a transit-free width regressor (2026-12-07)

**Regressor sets** (`scripts/phase5_regsets.py`, quick fits, hw 2, white
light): `dy` and the slice ratios help ch2 (233 -> 202 ppm) and ch3 (393 ->
216) but barely ch1 (153 -> 148), and leave red noise (binned x sqrt(N) up
to 2.0-2.3 at 32 integrations). Adding the PSF width `ds` of the brightest
slice cuts ch1 to 124 and ch2 to 142 ppm and whitens the residuals (binned
~0.9-1.0), **but moves the depth by -580 / -420 ppm**; `chi2` similarly
(+200 ppm, over-whitened). `dx_scale` is a flux scale and absorbs the
transit (depth -> 2,500 ppm): never a regressor. `bkg`, `dx` and the other
slices' terms do nothing.

**Why** (`scripts/phase5_dstransit.py`): the brightest slice's `ds` follows
the transit, d(ds) / d(relative flux drop) = **-0.080 (ch1, 57 sigma)**,
-0.038 (ch2, 27 sigma), -0.006 (ch3), +0.002 (ch4); the neighbouring slices
and `dy` do not. The PSF is narrower when the star is fainter, a
brighter-fatter-like effect strongest at the shortest wavelengths. It does
not bias the depths: box and optimal extraction agree (Rp/R* 0.15533 vs
0.15535 at hw 2), and the whole-slice rateints sums of Phase 3, which hold
all the light of each slice whatever the PSF width, give the same ch1 depth
(24,137 ppm, quick fit) as the optimal extraction at hw 4 (24,156) and hw 2
(24,129); ch2: 24,078 vs 24,100 / 24,125. But it makes `ds` unusable as a
plain regressor.

**`dsfast`** (`ds_fast()` in `scripts/phase5_white.py`, `DSFAST=1`): `ds`
of the brightest slice minus a fit of [1, t, t^2, exp(-t / 0.01 d),
transit flux drop], i.e. without its trend and its transit-shaped part; the
rest follows the pointing / focus. Joint NUTS white light, hw 2, with
`dsfast` added in every channel (`phase5/white_all_nuts_ap2_ds`; 312 s, R-hat
1.004, 0 divergences):

| Channel | jitter without -> with dsfast (ppm) | depth without -> with (ppm) |
| --- | --- | --- |
| 1 | 143 -> **116** | 23,953 +/- 80 -> 23,938 +/- 75 |
| 2 | 191 -> **141** | 24,024 +/- 66 -> 24,046 +/- 67 |
| 3 | 201 -> 201 | 23,750 +/- 50 -> 23,761 +/- 56 |
| 4 | 1,375 -> **1,077** | 23,803 +/- 265 -> 23,748 +/- 211 |

a/R* 8.9117 +/- 0.015, b 0.6641 +/- 0.0018 (both ~15% tighter). The
depths move by < 0.3 sigma. Spectroscopic fits (`phase5/spec_v1_ap2_ds`,
`logs/phase5_speccompare_ds.log`): bin depths unchanged (ch1 +0, ch2 +24,
ch3 +3, ch4 -13 ppm; rms 5-29), per-bin jitter -10% (ch1) and -8% (ch2),
ch2 red noise beta(16) 1.33 -> 1.08, depth errors ~1% smaller. **The gain is
mostly in the white light (the common mode)**; the bins are limited by their
own noise.

**Proposal:** for MIRI/MRS, add a transit-free PSF-width regressor in
jstark. It needs the transit shape (two passes: white-light fit, then
`ds` minus its fitted transit-shaped part), so it would go into the fitting
stage, not the extraction. Not implemented in jstark yet (your call); the
scripts do it.

## 11. Decisions taken; V2 / V3 extraction and fits (2026-12-07, afternoon)

**User decision (after the report doc):** go with all six recommendations
of section 0 and run V2 and V3.
- No group-level code; `star_frac=None`; `slice_frac=0.03` (unchanged).
- **MIRI/MRS default `aperture=2.`** (`config.MODE_DEFAULTS`; extraction
  guide updated). MRS tests pass (11).
- **`LightCurves.transit_free_regressor(name, planet, times=None, new=None,
  poly=2, ramp_tau=0.01)`** (fitting stage): the regressor minus a fit of a
  quadratic in time, an exponential ramp and the transit flux drop
  `1 - planet` (planet model of a first white-light fit, interpolated in
  time); stored as `<name>fast`, returns the transit coefficient. On V1 it
  reproduces the script's `dsfast` (coefficients -0.080 / -0.038 / -0.006,
  correlation 0.997). New test `test_transit_free_regressor`; fitting guide
  updated; 36 fitting tests pass. The V2 / V3 runs below still use the
  script version (`phase5_white.ds_fast`, same regressor).

**V2 / V3 runs** (`scripts/run_v23_fits.sh` -> `run_extract_fit.sh <visit> 2`,
now with `DSFAST=1`; products `Outputs/<visit>/phase2_ap2`, fits
`phase5/white_all_nuts_ap2_ds`, `phase5/spec_ap2_ds`): 29 min (V2) and 19
min (V3), memory >= 82% free.

- Slices: V2 ch1 110, 111, 112, 109 (star split 50 / 39%); ch2 207, 206,
  208, 205; ch3 308, 307, 309, 306; ch4 406, 405, 404, 407. V3 ch1 112, 113,
  111, 110, 114; ch2 207, 208, 206, 209; ch3 308, 307, 309, 310, 306; ch4
  406, 405, 404, 407, 408.
- `ds` per unit flux drop (brightest slice): V2 -0.026 / -0.026 / -0.009 /
  -0.020; V3 -0.065 / -0.022 / -0.010 / +0.000.
- White-light photon noise (ppm): V2 49 / 69 / 120 / 1,385; V3 48 / 80 /
  139 / 3,111.
- **V3 white light** (R-hat 1.004, 0 divergences): a/R* 8.920 +/- 0.016,
  b 0.6622 +/- 0.0018; depths 1C 24,278 +/- 57, 2C 23,929 +/- 60, 3C 24,173
  +/- 63, 4C 20,585 +/- 1,437 ppm; jitter 109 / 184 / 285 / 6,393 ppm (~2.1-2.3x
  photon).
- **V3 spectrum:** weighted means 1C 24,216 +/- 24 (chi2 15.7 / 15), 2C
  23,939 +/- 30 (16.2 / 15), 3C 24,237 +/- 54 (18.1 / 11); bin errors 97 /
  120 / 181 ppm; p2p / err 1.4-2.1. **4C (24.5-27.5 um) unusable:** bins
  10,700-39,600 ppm, chi2 1,059 / 5, errors ~1,900 ppm.
- **V2 white light did not converge** (R-hat 1.53, ESS 7, 20 divergences):
  chain 3 stuck in a short-ramp mode of ch2 (ramptau 0.006 d, lnL 16 lower);
  the other three agree (ch2 ramptau ~0.21 d, near the prior edge 0.254;
  Rp/R* 0.1551; a/R* 8.911, b 0.6597 in all chains). The V2 spectrum
  (`spec_ap2_ds`) used this fit's medians: to be redone.
- **Refit started and stopped at the user's request** (seed 1, 24 starts:
  `scripts/run_v2_refit.sh`, env `NUTS_SEED` / `NUTS_NSTART` now read by
  `phase5_white.py`; output `white_all_nuts_ap2_ds_s1`, `spec_ap2_ds_s1`);
  killed during warmup, no products (the partial folder was removed).
- **Resumed (user, same day).** The seed-1 / 24-start refit
  (`white_all_nuts_ap2_ds_s1`) had the same stuck chain (chain 0, lnL 6432.7
  vs 6449): the best start is always the prior centre, whose L-BFGS ends at
  log density 5,685 (far from the posterior maximum) with a non-positive-
  definite Hessian, so the Laplace widths are floored at 10 and the chain
  starts scatter widely. **jstark JAX backend issue (not changed; for the
  user):** for ~55-parameter joint fits the MAP search does not converge and
  the seed does not change the best start.
- **Fix used:** `NUTS_INIT_FROM=<fit>` in `phase5_white.py` starts every chain
  at the medians of the best chain of an earlier fit
  (`scripts/run_v2_refit_init.sh`; fits `white_all_nuts_ap2_ds_i`,
  `spec_ap2_ds_i`). R-hat 1.0035, ESS >= 271, 62 divergences (probably ch2
  ramptau near its prior edge 0.254 d).
- **V2 white light:** a/R* 8.910 +/- 0.019, b 0.6597 +/- 0.0022; depths 1B
  23,797 +/- 89, 2B 24,066 +/- 89, 3B 23,971 +/- 70, 4B 23,699 +/- 441 ppm;
  jitter 142 / 255 / 205 / 1,815 ppm (photon 49 / 69 / 120 / 1,385: 2.9x,
  3.7x, 1.7x, 1.3x; ch1-2 noisier than V1 / V3, the ch1 star sits on a slice
  edge). 1B residuals show a +300 ppm bump near -0.4 h and a dip near +0.3 h
  (spot crossing?).
- **V2 spectrum:** 1B 23,811 +/- 26 (chi2 10.8 / 15), 2B 24,052 +/- 30
  (10.0 / 15), 3B 23,983 +/- 37 (22.2 / 11), 4B 23,814 +/- 380; bin errors
  107 / 118 / 131 / 1,123 ppm; p2p / err 1.3-1.9. Same as the spectrum from
  the stuck-chain fit (per bin -3 ppm, rms 9): the spectrum only takes the
  orbit and ramptau medians.
- **Orbit consistency:** a/R* 8.911 +/- 0.015 (V1), 8.910 +/- 0.019 (V2),
  8.920 +/- 0.016 (V3); b 0.6641 +/- 0.0018, 0.6597 +/- 0.0022, 0.6622 +/-
  0.0018 (V1-V2 1.5 sigma).

**Three-visit spectrum** (`scripts/joint_figures.py`; `Outputs/joint/`:
`spectrum_joint.png`, `spectrum_joint.csv`, `overlaps.csv`,
`whitelight_V2.png`, `whitelight_V3.png`). Depth of adjacent sub-bands in
their common range (weighted mean of the overlapping bins):

| pair | range (um) | depth 1 | depth 2 | 2 - 1 (ppm) |
| --- | --- | --- | --- | --- |
| 1A / 1B | 5.65-5.75 | 24,008 +/- 66 | 23,845 +/- 76 | -163 +/- 101 |
| 1B / 1C | 6.52-6.64 | 23,892 +/- 61 | 24,269 +/- 61 | **+377 +/- 87** |
| 1C / 2A | 7.50-7.67 | 24,113 +/- 58 | 24,345 +/- 54 | +232 +/- 79 |
| 2A / 2B | 8.66-8.78 | 23,815 +/- 73 | 24,092 +/- 85 | +277 +/- 112 |
| 2B / 2C | 10.00-10.14 | 23,984 +/- 97 | 24,000 +/- 78 | +16 +/- 125 |
| 2C / 3A | 11.53-11.71 | 24,035 +/- 103 | 23,548 +/- 78 | **-487 +/- 129** |
| 3A / 3B | 13.33-13.48 | 24,065 +/- 149 | 23,792 +/- 131 | -274 +/- 198 |
| 3B / 3C | 15.40-15.58 | 23,668 +/- 156 | 23,913 +/- 165 | +245 +/- 227 |

- Several adjacent sub-bands disagree by 200-500 ppm (up to 4 sigma); the
  joint spectrum looks like a sawtooth of sub-band levels and slopes (1B low
  ~23,800, 1C high ~24,250, 2A falling 24,400 -> 23,800, 3A low ~23,700, 3C
  high ~24,300). The visit order does not give one consistent offset per
  visit (V2 - V1: -163, +277, -274 in ch1-3), so it is not a simple
  per-visit depth offset (unocculted spots would also be far smaller than
  1-2% at 6-17 um). Candidates: band-edge bins (low throughput, fringes,
  the alpha / wavelength extension at the slice ends), per-bin limb
  darkening free (q1, q2 uniform) trading with depth, spot crossings (V2
  1B residuals), dilution by the background region at the edges.
- Channel 4: 4A / 4B / 4C bins have errors 500-2,400 ppm; 4C (V3, 24.5-27.5
  um) bins scatter between 10,700 and 39,600 ppm: drop it.

**Next (not started):** test the sub-band edges (bins away from the edges,
limb darkening fixed to a common law per channel, wider overlap bins) to
see whether the sub-band offsets are reduction systematics or between-visit
changes; then the report update.


**Still to do:** V2 refit + spectrum; V2 / V3 report figures; joint
three-visit spectrum with offsets checked in the band overlaps (1A/1B
5.65-5.75 um, 1B/1C 6.52-6.64 um, ...); decide on 4C (drop or rebin
heavily); commit when asked.

## 12. One orbit for the three visits; sub-band offset tests; MIRI LRS (2026-12-07, evening)

**User decisions:** a joint white-light fit of all visits / channels (one orbit, then the
spectroscopic bins with it); reduce the public MIRI LRS transit (GO 2001, PI Min,
2022-09-16) for an independent 5-12 um spectrum and a joint MRS + LRS white-light fit; order:
report update -> joint MRS fit -> offset tests -> LRS -> joint MRS + LRS orbit -> final spectra.
The report doc was renamed "MIRI MRS time series in jstark: HD 189733 b, three visits".

**Joint MRS white light** (`scripts/phase5_joint.py white_joint_mrs`; `Outputs/joint/phase5/`):
11 datasets (V1CH1-4, V2CH1-4, V3CH1-3; 4C left out), 147 parameters; shared a/R*, b and a
linear ephemeris (t0 at V1, P free); per dataset Rp/R*, q1, q2, ramp, time, dy, slice ratios,
dsfast. Chains started at the per-visit medians (the MAP search does not converge at this
size). NUTS 4 x 1000 in 50 min, R-hat 1.012, ESS >= 309, 2 divergences.
- a/R* 8.9150 +/- 0.0096, b 0.6620 +/- 0.0011, P 2.21857513 +/- 1.3e-7 d, t0 2460058.825230
  +/- 8.3e-6 BJD_TDB. Per-visit mid-times lie on it within 2 s.
- Depths (ppm): V1 23,839 / 23,986 / 23,732 / 23,729; V2 23,950 / 24,094 / 24,005 / 23,744; V3
  24,244 / 23,912 / 24,164 (errors 48-73, ch4 217 / 445), 20% tighter than per visit and
  shifted by up to 150 ppm (V2 ch1 +153).

**Offset tests** (`scripts/phase5_spec_joint.py`, `run_spec_joint.sh`: per visit, datasets named
as in the joint fit so its orbit and ramp time scales carry over; usual bins and one bin
exactly on each overlap range; limb darkening free or fixed to the sub-band's white-light
q1, q2; 12 fits in 28 min. `scripts/analyse_offsets.py` -> `Outputs/joint/offsets_summary.csv`):

| pair | per-visit orbits | joint orbit | + LD fixed | overlap bins | overlap bins, LD fixed | inner-bin lines |
| --- | --- | --- | --- | --- | --- | --- |
| 1A/1B | -163 +/- 101 | -29 +/- 99 | +44 +/- 60 | +28 +/- 125 | +73 +/- 66 | +27 +/- 77 |
| 1B/1C | +377 +/- 87 | **+321 +/- 82** | **+293 +/- 52** | **+327 +/- 101** | **+271 +/- 61** | **+371 +/- 76** |
| 1C/2A | +232 +/- 79 | +214 +/- 82 | +63 +/- 56 | +122 +/- 122 | +54 +/- 75 | +135 +/- 77 |
| 2A/2B | +277 +/- 112 | **+323 +/- 107** | **+396 +/- 89** | +343 +/- 139 | **+405 +/- 114** | **+448 +/- 83** |
| 2B/2C | +16 +/- 125 | +4 +/- 122 | -49 +/- 107 | -33 +/- 157 | -59 +/- 142 | +38 +/- 91 |
| 2C/3A | -487 +/- 129 | **-505 +/- 128** | **-483 +/- 117** | **-586 +/- 156** | **-581 +/- 144** | -292 +/- 106 |
| 3A/3B | -274 +/- 198 | -242 +/- 197 | -275 +/- 179 | -346 +/- 206 | -373 +/- 187 | -27 +/- 126 |
| 3B/3C | +245 +/- 227 | +213 +/- 220 | +123 +/- 202 | +159 +/- 226 | +76 +/- 207 | -21 +/- 150 |

(later sub-band minus earlier, ppm; bold >= 3 sigma.)
- The joint orbit removes the 1A/1B offset (orbit-driven) and moves sub-band means by 5-86
  ppm; three offsets stay at 3-5 sigma in every variant: **1B/1C (+300), 2A/2B (+350),
  2C/3A (-500)**.
- Fixed limb darkening changes them little (it removes most of 1C/2A).
- Edge bins are not anomalous: residuals from lines through each sub-band's inner bins
  average -0.07 sigma (rms 1.2 sigma, 18 edge bins); the lines give the same offsets.
- The offsets are not one constant per visit (V2 - V1: ~0 in ch1, +323 in ch2, -242 in ch3).
- So far: real between-visit differences (star) or a sub-band-dependent systematic in the
  MRS data; LRS (one instrument across 1B/1C, 2A/2B, 2C/3A) to arbitrate.

**MIRI LRS** (`/Volumes/Jayshil SSD/JWST/hd189/LRS/`: `scripts/`, `Outputs/`):
- Data: GO 2001 (PI Min), SLITLESSPRISM, FASTR1, 5 groups, 17,656 integrations of 0.954 s
  (4.7 h, phase 0.946-1.034), 7 segments; TA images alongside.
- Stage 1 + 2 + cleaning (`run_stage1.py`, jstark MIRI/LRS defaults = official TSO recipe,
  ramp_fit 4 cores): saturation map 11 min, Stage 1 ~2.5 min per segment, peak RSS 8.6 GB,
  >= 71% memory free (ran alongside the joint NUTS fit). Cleaning: 3,764 DQ bad + 135
  hot / noisy pixels; 1.1-1.7 transient flags per integration, except segment 7 (6.0): a
  burst of ~11,800 flags in its integrations 1500-1750 (global ~16,640-16,890, after egress),
  87% on the trace at rows 386-388 (the 5-um end), columns 34-39; a brief pointing glitch
  (dy spike to 0.04 px) at ~4.47 h.
- Extraction (`extract.py`, defaults: 5.01-11.99 um, aperture 5, PSF from all integrations,
  174 s): dy rms ~4 mpx; white light p2p 279 ppm per integration vs 199 expected (1.4x);
  20 bins 1.21-1.33x.
- Raw white light: clean transit; exposure-start ramp in the first ~0.3 h; `ds` follows the
  transit (brighter-fatter, -0.049 per unit flux drop), so `dsfast` is used as for MRS.
- White-light fit (`white.py`): first 380 integrations and +/-20 around the glitch dropped
  (450 in all); P fixed to the MRS ephemeris; ramp + time, dy, dsfast; NUTS 4 x 1000, 50
  min, R-hat 1.006, ESS >= 576, 6 divergences. Depth 23,855 +/- 37 ppm, jitter 214 ppm
  (per integration), q1 0.013, ramp 930 ppm with tau 34 min.
  - t0 = 2459839.186294 +/- 0.000004: 0.2 s from the MRS ephemeris (epoch -99).
  - **a/R* 8.859 +/- 0.006, b 0.6680 +/- 0.0006** vs the joint MRS 8.915 +/- 0.010, 0.6620 +/-
    0.0011: ~5 sigma apart (inclination 85.675 vs ~85.73 deg).
- Spectroscopic fits (`spec.py`; a/R*, b, P fixed to the joint MRS orbit, t0 and ramp tau from
  the LRS white fit; time bins of 10 integrations): in the MRS bins (`spec_mrsbins`, 93
  bins, 12 min) and in 28 bins of 0.25 um (`spec_native`, 4 min). Comparison:
  `MRS/scripts/compare_lrs.py` -> `Outputs/joint/mrs_minus_lrs.csv`, `spectrum_mrs_lrs.png`.
- **The LRS spectrum has two bad ends:**
  - < ~6.3 um: depth too shallow, growing to -1,100 ppm at 5.1 um (22,860 vs ~24,000; MRS 1A
    is flat at ~23,900 there). The core column at row 388 (5.0 um) runs at 92,000 DN/s and
    its last group saturates in every integration (rows 382-392, 5.0-5.45 um).
    `LRS/scripts/diag_columns.py` (crude in/out depths per row): the core column's depth
    falls with count rate (18,600 at 5.0-5.5 um vs 24,100 in the columns next to it;
    still -500 ppm at 9-10.5 um) and the wings go the other way (brighter-fatter: the PSF
    narrows in transit); box sums converge by half-width 5 (hw5 = hw7 within 20 ppm), yet the
    total is still ~900 ppm shallower at 5.0-5.5 than at 6.5-7.5 um. A count-level loss of
    signal in the bright rows (nonlinearity at high counts), not an aperture loss.
    Argyriou et al. 2023 (MIRI brighter-fatter paper, arXiv:2303.13517) report exactly this
    for this data set: HD 189733 b LRS depth ~10% too shallow at 5 um (Min et al. in prep).
    Dyrek et al. 2024 (WASP-107 b, arXiv:2311.12515) derived a data-driven linearity
    correction for LRS; not attempted here.
  - > ~10.5 um: depth +400-600 ppm above MRS 2C/3A: the LRS 'shadowed region' (Bell et al.
    2023, 2024: ramps of > 1 h and pipeline-dependent depths at 10.6-11.8 um).
- **MRS - LRS in the clean range 6.3-10.5 um** (57 matched bins): +42 +/- 17 ppm overall.
  Per sub-band 1B +73 +/- 55 (5 bins), 1C +208 +/- 31, 2A +2 +/- 32, 2B -62 +/- 34, 2C -195 +/- 69
  (4 bins). Steps implied by the LRS vs the MRS overlaps:
  - 2A/2B: -64 +/- 47 vs +323: no sub-band-wide offset; the overlap step is local (2A's red
    end low, 2B's blue end high around 8.7 um, both relative to LRS).
  - 1B/1C: +135 +/- 64 vs +321: about half survives; 1C (V3) sits ~200 ppm above LRS, 1B,
    2A.
  - 2C/3A: not testable (3A is in the shadowed region).
  - Within a sub-band, chi2/dof of MRS - LRS is 1.3-3.6: MRS bins are narrower than the LRS
    resolution (R ~ 40-160), so LRS in MRS bins is smoothed and correlated.
- Joint MRS + LRS white-light fit: `MRS/scripts/phase5_joint_lrs.py` (12 datasets; LRS
  restricted to 6.3-10.5 um and binned by 10 integrations; own depth, LD, ramp, time, dy,
  dsfast; start from `white_joint_mrs` and the LRS white fit of the same range,
  `white_clean_b10`); `run_joint_lrs.sh`.
- LRS white light in 6.3-10.5 um alone (`white_clean_b10`, 145 channels, time bins of 10, NUTS
  88 s, R-hat 1.010, ESS tail 160, 63 divergences): depth 24,103 +/- 49 ppm (vs 23,855 for
  5-12 um), a/R* 8.876 +/- 0.008, b 0.6662 +/- 0.0009, jitter 105 ppm per 9.5-s bin. The
  geometry moves towards MRS: ~3 sigma from the joint MRS orbit (was ~5), so part of the
  tension came from the biased ends.

**Joint MRS + LRS white-light fit** (`white_joint_mrs_lrs`; NUTS 4 x 1000, 47 min, 9
divergences): max R-hat 1.040, ESS tail 60, both from V2CH2's ramp (tau ~0.2 d, degenerate
with its baseline; the next worst R-hat are V2CH2 offset and slope); the shared parameters mix
well (ESS ~4,000; the four chains' a/R* medians agree to 0.0007).
- **a/R* 8.8908 +/- 0.0059, b 0.66476 +/- 0.00071** (between MRS alone 8.915 / 0.6620 and
  LRS 6.3-10.5 alone 8.876 / 0.6662; 2.4 and 1.9 sigma of each), P 2.21857507 +/- 0.00000009
  d, t0 2460058.8252302 +/- 0.0000083.
- Depths (ppm): V1 23,850 / 23,999 / 23,742 / 23,749; V2 23,959 / 24,098 / 24,007 / 23,759;
  V3 24,251 / 23,923 / 24,176; LRS (6.3-10.5 um) 24,113 +/- 34. Within 10 ppm of the joint
  MRS fit's depths.
- Final spectra with this orbit (`run_final_spec.sh`): MRS `V*_final_bins` (usual bins, LD
  free), LRS `final_mrsbins`, `final_native` (spec.py geometry `joint:white_joint_mrs_lrs`).

**Final spectra** (joint MRS + LRS orbit; `run_final_spec.sh`, MRS 3 min per visit, LRS 13 + 4
min): the MRS spectra moved by +11 ppm on average (rms 4) from the MRS-only joint orbit.
`compare_lrs.py final_bins final_mrsbins final_native _final` -> `Outputs/joint/`
`spectrum_mrs_lrs_final.png` (unreliable LRS ranges shaded), `mrs_minus_lrs_final.csv`,
`spectrum_mrs_final.csv`, `spectrum_lrs_final.csv` (`clean` flag for 6.25-10.5 um);
`joint_white_figure.py` -> `whitelight_joint_mrs_lrs.png`.
- MRS - LRS in 6.3-10.5 um: **+13 +/- 17 ppm** (57 bins). Per sub-band 1B +41 +/- 55, 1C +180
  +/- 31, 2A -24 +/- 31, 2B -96 +/- 33, 2C -220 +/- 68. Steps via LRS: 1B/1C +139 +/- 63 (MRS
  overlap +323), 1C/2A -204 +/- 44 (+209), 2A/2B -72 +/- 46 (+317), 2B/2C -124 +/- 76 (+13).
- Conclusion: the absolute MRS depth level agrees with LRS; sub-band levels carry a
  systematic of about +/-150 ppm (1C high, 2B/2C low); the 2A/2B overlap jump is local to the
  sub-band ends. 3A-4C have no independent reference.
- Report doc (rev 15) updated: sections "One orbit for all three visits", "The sub-band
  offsets: tests", "MIRI LRS: an independent check at 5-12 um", "One orbit for MRS and LRS
  (final)"; summary, open issues and sources.
- Possible next steps (user's call): data-driven LRS linearity correction (Dyrek et al. 2024)
  for 5-6.3 um; a per-sub-band offset / systematic error when interpreting; why 1C and the 2A
  red end depart from LRS; commit the jstark changes.

## 13. Noise budget of the MRS spectra vs photon noise and the ETC (2026-12-07, night)

Scripts (`MRS/scripts/`): `noise_budget.py <kind>` (per bin: pipeline error e, fitted jitter,
residual rms, depth error from a Fisher matrix with the fit's own model and e alone =
"photon", with sqrt(e^2 + sigma_w^2) = "white"), `etc_mrs.py` (pandeia 2026.7, env gentso,
`mrs_ts`, FASTR1, 30 groups, 1 integration; PHOENIX 5050 K / 4.5 normalised to Ks = 5.541;
default background; IFU aperture radius 0.5/0.7/1.0/1.5" for ch1-4), `etc_compare.py <kind>`.
Outputs `Outputs/joint/noise/`. PandExo has no MRS mode; pandeia is its engine.

Median per sub-band, depth error per bin (ppm):

| sub | photon (pipeline e) | ETC | fit, LD fixed | fit, LD free (final) | ETC e/int vs pipeline e |
| --- | --- | --- | --- | --- | --- |
| 1A | 37 | 71 | 56 | 102 | 1.95x |
| 1B | 33 | 73 | 58 | 95 | 2.2x |
| 1C | 33 | 66 | 64 | 101 | 2.0x |
| 2A | 46 | 75 | 73 | 103 | 1.6x |
| 2B | 53 | 89 | 93 | 111 | 1.7x |
| 2C | 52 | 82 | 102 | 120 | 1.6x |
| 3A | 53 | 87 | 103 | 122 | 1.6x |
| 3B | 67 | 106 | 110 | 126 | 1.6x |
| 3C | 81 | 126 | 175 | 183 | 1.6x |
| 4A | 185 | 425 | 449 | 498 | 2.3x |
| 4B | 642 | 1183 | 1106 | 1114 | 1.9x |

- Pipeline errors = Poisson noise of the collected electrons (DN/s x CRDS gain, ramp factor
  1.2) in ch1-2 (ratio 0.99-1.06); background / read noise on top in ch3-4.
- Achieved / photon: 2.1-3.0 (LD free), 1.6-2.2 (LD fixed). Two parts: (1) white excess per
  integration, sigma_w / e = 1.2-1.9 (total noise 1.5-2.1x photon in ch1-3; already in 2.8-s
  group differences, section 5); (2) free LD per bin: x1.6-1.8 in ch1, x1.15-1.4 in ch2,
  <= x1.1 beyond (LD fixed: fit = white Fisher expectation, 0.99-1.03).
- Red noise small: rms of binned residuals / white expectation 1.0-1.2 at 6, 11, 23 min.
- ETC: per-integration relative noise ~2x the pipeline errors (also above the achieved
  residual rms), because it collects 1.3-2.0x fewer electrons than our slice extraction
  (aperture, throughput model, gain conversion) and carries excess-noise factors (shot 1.3,
  read 1.23) plus cube-aperture background subtraction. Achieved errors: 0.8-1.4x ETC with LD
  fixed, 1.2-1.5x with LD free.
- Gain: CRDS selects jwst_miri_gain_0054 (4.22 e/DN) for MIRIFUSHORT SHORT but 0007 (5.5) for
  MEDIUM/LONG, 0006/0033 (5.5/4.84) for MIRIFULONG (same context jwst_1639): the electron
  counts and "photon noise" are uncertain by ~25% in variance; a lower true gain would turn
  part of the excess into photon noise.

## 14. MIRI LRS data-driven linearity: what works and what does not (2026-12-08)

The user asked for an opt-in data-driven linearity correction for the LRS short end and wants it
to stay opt-in (never a default for MIRI or any instrument). Scripts are in hd189/LRS/scripts
(`lin_step0_cubes.py` to `lin_step4_levelmodel.py`); outputs are in
hd189/LRS/Outputs/linearity.

**Validation.** For each detector row, the transit depth is measured separately from each
group increment (inc1 to inc3; 4 groups after lastframe). The flux is the box sum of columns
31-41 minus 11 x the median of columns 26-28 and 44-46. If the response is linear, all three
increments give the same depth.

- **Background subtraction is essential.** Without it, inc2 is 200-500 ppm low at 7.5-10.5
  um.
- **With background subtraction, the CRDS-only increments agree** at 6-10.5 um (to within
  about 1 sigma, ~15 ppm). The CRDS linearity is therefore fine there.
- **At 5-6 um the depth drops with accumulated charge.** For 5.25-5.5 um the depths are 23405,
  23068 and 22417 ppm for inc1 to inc3. The drop is steeper than a quadratic would give.

**Curvature-based corrections fail.** Both versions fit the out-of-transit mean ramp with
s_m = s - a s^2 (jstark `DataLinearity` step):

- **Per pixel.** The core and wing corrections do not cancel, because brighter-fatter charge
  stays inside the aperture. The slope depth at 6.5-10.5 um rises by about 400 ppm, and inc3
  moves away from the other increments.
- **Per row (aperture-tied).** Each row's net curvature is applied as one fractional correction
  to all of its pixels. Even with background subtraction, the depth at 6.5-10.5 um still rises
  by +400-470 ppm, and the increments spread.

Reason: the aperture sum keeps a ramp curvature of about 1.5% at 6.5-10.5 um. That curvature
scales linearly with flux, so it does not bias the depth. Curvature measured out of transit
therefore says nothing about the flux response.

**Per-pixel lower saturation threshold also fails** (`lin_step3_threshold.py`). Dropping groups
above a raw level per pixel makes the core and the wings use different groups, which again
breaks the brighter-fatter balance. The depth then keeps rising as the threshold is lowered,
with no plateau.

**What works: a transit-calibrated response function** (`lin_step4_levelmodel.py`). The model
is

    depth_{row,k} = delta_row * (1 - A (L_{row,k} / 5e4)^p)

- L is the raw level of the brightest aperture pixel at the middle of increment k.
- A and p are shared by all rows (one detector-level function); delta_row is free for each row.
- The fit uses rows 330-391 (5.0-7.6 um).

Results:

- The best power is p ~ 6 (A = 0.097, chi2 = 436 for 123 dof; p = 5 and p = 8 are close).
- The loss sets in steeply above about 30k raw DN. Inc1 is unbiased (f < 0.3%), and only the
  later increments lose signal.
- For the ramp slope (jwst high-S/N weighting), f_eff is about 2.5% at 5.25-5.5 um, 1% at
  5.5-5.75 um, 0.6% at 5.75-6 um and 0.2% at 6-6.5 um.
- The final LRS spectrum divided by (1 - f_eff), for p = 6:

  | um        | LRS   | corrected | MRS        |
  |-----------|-------|-----------|------------|
  | 5.00-5.25 | 22908 | 23875     | 23947 ± 47 |
  | 5.25-5.50 | 23178 | 23788     | 23756 ± 52 |
  | 5.50-5.75 | 23504 | 23778     | 23982 ± 38 |
  | 5.75-6.00 | 23721 | 23853     | 23922 ± 48 |
  | 6.00-6.25 | 23612 | 23677     | 23839 ± 51 |

  The p-dependence is ±60 ppm at 5.0-5.5 um and ±50 ppm beyond. The residual MRS - LRS
  differences of 70-200 ppm are the same size as in the clean range (6.5-6.75 um: +180 ppm).

The correction acts like a wavelength-dependent dilution. It can be applied in the fit as a
fixed or Gaussian-prior juliet `mdilution` = 1 - f_eff for each bin, without touching the data.
**User decision (2026-12-08).** The response-function approach is not pursued for now. The
per-pixel `DataLinearity` Stage 1 step was removed from jstark, because it fails this
validation. The removal covered `jstark/reduction/linearity.py`, its tests, the
`data_linearity` step in Stage 1 and in the MIRI recipe, and the reduction user-guide section.
The LRS spectrum stays as it was, clean only at 6.3-10.5 um. The analysis scripts
(lin_step*.py, run_lin_step0.sh), their logs and Outputs/linearity (3.9 GB of ramp cut-outs)
were deleted from hd189/LRS at the user's request. The script names quoted above are for the
record only.
