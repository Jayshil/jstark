JWST time-series reduction
==========================

``jstark.reduction`` takes raw JWST time-series data (``*_uncal.fits``) to a
cleaned 3D cube (time x 2D image) ready for spectral extraction or
photometry. It is modular: every step can be run on its own and every
intermediate product can be inspected.

Supported modes: NIRSpec BOTS (PRISM, G395H, G235H, G395M, G235M), NIRISS
SOSS, NIRCam long-wave grism (F444W, F322W2), MIRI LRS (slitless), MIRI
imaging (F1500W) and, in development, MIRI MRS (integral field).

Overview
--------

1. :class:`~jstark.reduction.Stage1` -- detector processing, ``uncal`` ->
   ``rateints``. Wraps every ``jwst`` Detector1 step and adds custom steps:

   * ``consistent_saturation`` -- partially saturated pixels use the same
     set of groups in every integration of the exposure (a quick pre-pass
     over all segments builds the map; ``scope='segment'`` avoids the
     pre-pass). Otherwise a pixel that saturates at group 5 in some
     integrations and not in others switches between 4- and 5-group slopes,
     which differ by several per cent.
   * ``custom_bias`` -- scaled CRDS superbias (Eureka!-style), a superbias
     measured from the data (``median(2 g0 - g1)``), or a user bias.
   * ``group_bkg`` -- group-level background / 1/f subtraction:
     column-by-column (NIRSpec, NIRISS), row-by-row and
     amplifier-by-amplifier (NIRCam), with ``'median'``, ``'poly'``, the
     ``'diff'`` (difference-image, exoTEDRF-like), the ``'readout'``
     (read-time model with a common mode across amplifiers) or the
     ``'rowcol'`` (row offset common to all amplifiers, then column offsets)
     algorithm. The direction and method are only defaults, e.g.
     ``s1.set('group_bkg', axis='column', method='poly')``.
     With ``'diff'`` / ``'readout'``, ``wing_frac`` (or ``wing_max``) also
     measures the offsets on the faint wings of the trace: pixels whose
     median signal per group is below ``wing_frac`` times the peak signal
     per group (or below ``wing_max`` DN), with at least ``wing_min_pixels``
     of them per amplifier-row. The difference images remove the static
     stellar light, and in the faint wings flux changes are far smaller than
     the 1/f offsets, so only the bright core rows are left to the model.
     The threshold is measured on the first segment and reused for all
     (``Stage1.wing_threshold``). A relative threshold keeps the same rows
     measured whatever the brightness of the star. **Not a default:** the
     wing pixels let the transit (or eclipse) into the 1/f model. On the
     WASP-39 b NIRCam F322W2 transit, ``wing_frac=0.04`` diluted the depths
     by 70 ppm and raised the white-light red noise, although it lowers the
     point-to-point scatter of data without a transit. NIRCam default
     (2026-11-17): ``'readout'`` on background pixels only
     (``readout_order=1``).
   * ``temporal_jump`` -- jump detection in the time domain: each pixel's
     group differences are compared with a running median over
     integrations. Jumps are either repaired (default for short ramps) or
     flagged for ramp fitting.

2. :class:`~jstark.reduction.Stage2` -- wavelength solution only
   (``assign_wcs``), evaluated on the full subarray (PASTASOSS maps for
   SOSS). Optional ``flat_field`` / ``photom`` etc.

3. :class:`~jstark.reduction.ExposureCleaner` -- cleaning of the whole
   exposure *segment by segment* (segments are never stitched, so memory
   use does not grow with the length of the observation):

   * pass 1 streams through all segments and builds the exposure-wide
     median frame, temporal-scatter image, persistent bad-pixel map (DQ +
     hot / noisy pixels), trace / background masks and the per-pixel noise
     used for cosmic-ray detection;
   * pass 2 cleans each segment (error fixing, time-domain cosmic-ray
     detection with a leave-one-out running median, bad-pixel replacement,
     optional background subtraction), padded with a few integrations from
     the neighbouring segments so that segment boundaries are handled as in
     a stitched cube, and writes ``<root>-segNNN_<det>_cleaned.fits``
     (``SCI``, ``ERR``, ``BADPIX``, ``CRMASK``, ``INT_TIMES``, ``TRACEMASK``);
   * a small ``<exposure>_cleaninfo.fits`` holds the masks, median frame,
     wavelength map, all times and the list of segment files.

   :class:`~jstark.reduction.CubeCleaner` does the same for a single
   in-memory cube (one segment) and is what ``ExposureCleaner`` uses
   internally.

All segments (``-seg001``, ``-seg002``, ...) of an exposure are found and
processed automatically. If a directory contains several exposures (e.g. the
SOSS F277W exposure next to the time series), the one with most
integrations is used unless ``exposure=`` is given.

Quick start
-----------

.. code-block:: python

    from jstark.reduction import Stage1, Stage2, ExposureCleaner, CubeCleaner

    # --- Stage 1 ---------------------------------------------------------
    s1 = Stage1('/data/NRS1', outdir='/data/NRS1/reduction')
    s1.show()                                   # the recipe for this mode
    s1.set('group_bkg', method='poly', poly_order=1)   # change a step
    s1.set('dark_current', skip=False)          # switch a step on
    s1.run()                                    # all segments

    # --- Stage 2 ---------------------------------------------------------
    s2 = Stage2('/data/NRS1/reduction')
    s2.run()                                    # writes *_wavelength.fits

    # --- Cleaning (segment by segment) ------------------------------------
    ec = ExposureCleaner('/data/NRS1/reduction', wavelength=s2.wavelength_file())
    ec.compute_global()                         # pass 1: masks, bad pixels, noise
    info = ec.run(background=True)              # pass 2: clean + save every segment

    # later, e.g. for extraction: one segment at a time
    ec = ExposureCleaner.load(info)
    for i, seg in ec.iter_segments():
        ...                                     # seg is a CubeCleaner (data, err, masks, times)

    # interactive inspection of a single segment
    cc = CubeCleaner.from_files('/data/NRS1/reduction', segments=[0])
    cc.fix_errors(); cc.find_hot_pixels(); cc.find_cosmic_rays(); cc.replace_bad_pixels()

When running from a script (not a notebook), wrap the code in
``if __name__ == '__main__':`` because ramp fitting uses multiprocessing.

Inspecting intermediate steps
-----------------------------

The pipeline can be stopped after any step and resumed from the in-memory
model:

.. code-block:: python

    m = s1.run(segments=[0], stop='refpix')        # returns the RampModel
    # ... look at m.data, m.groupdq ...
    s1.build_trace_mask(m)                         # or s1.set_trace_mask(mask)
    s1.run(segments=[0], start='group_bkg', model=m)

Intermediate ramps can be written with ``s1.run(save_after=['refpix'])``.
Diagnostics of the custom steps (removed 1/f stripes, jump statistics, the
trace and background masks) are stored in ``s1.diagnostics`` and in a
``*_stage1diag.npz`` file per segment. :mod:`jstark.reduction.diagnostics`
provides plotting functions for all of them.

.. _overwrite:

Running again: ``overwrite``
----------------------------

Every ``run`` method (and ``compute_saturation_map``, ``compute_global``,
``fit_psf``, ``optimise`` and the fits) takes ``overwrite``, ``False`` by
default: what was already made is loaded instead of made again, so a notebook
can be re-opened and run from the top. ``overwrite=True`` makes it again.

With ``overwrite=False``:

==========================================  ==================================
On disk                                     What happens
==========================================  ==================================
nothing                                     the step runs
complete product, same settings and inputs  loaded (a line says from when)
some segments done                          only the others are processed
file whose writing was interrupted          made again
product made with other settings or inputs  ``ProductMismatchError``, with the
                                            list of differences; nothing is
                                            touched
product made by an older jstark             loaded with a notice if the file is
                                            complete (its settings are unknown)
==========================================  ==================================

.. code-block:: python

    s1 = Stage1(data, outdir=red)
    s1.run()                          # second time: loads the rateints files
    s1.set('group_bkg', method='poly')
    s1.run()                          # ProductMismatchError: method 'median' -> 'poly'
    s1.run(overwrite=True)            # processes all segments again

Stage by stage:

* ``Stage1.run`` restores the masks, wing threshold and group range found on
  the first segment, so an interrupted run continues as if it had not been.
  Runs given ``model=``, or stopping before ``ramp_fit``, always execute.
  After loading, ``s1.model`` stays ``None``.
* ``Stage1.compute_saturation_map`` loads a map made from the requested
  segments or from the whole exposure. ``Stage1.run`` refuses segments made
  with a map of *other* segments (e.g. a one-segment test).
* ``ExposureCleaner.run`` keeps segments cleaned earlier with the same settings
  in the info file. Cleaning depends on all segments: cleaning after more
  segments were added needs ``overwrite=True``.
* ``remove_inputs=True``: the deleted ``rateints`` are described by the info
  file. ``Stage1.run`` does not make them again; cleaning again needs
  ``Stage1.run(overwrite=True)`` first.
* ``SpectralExtractor.fit_psf`` and ``optimise`` (also of ``Photometry``) never
  raise: with other settings they compute. A new PSF replaces the saved one
  unless existing spectra were made from that; then use ``overwrite=True`` in
  ``run`` (or ``fit_psf``).

How it works: each output folder holds one ``<exposure>_products.json`` with
the settings, the content identifiers of product and inputs, and whether the
file was completed (:mod:`jstark.reduction.products`). Deleting that file makes
the products count as made by an older jstark; deleting a product makes the
step run again. Number of cores, memory limits and ``verbose`` are ignored.

**Not detected:** changes of the jstark code or of the CRDS context. Use
``overwrite=True`` after updating either.

.. _disk-space:

Disk space
----------

Each stage reads the previous stage's files, so intermediate products are
needed until the next stage has run. Three options keep the total small:

* ``s1.run(save_variances=False)``: the ``rateints`` files are written without
  ``VAR_POISSON`` and ``VAR_RNOISE`` (40 per cent smaller; jstark uses only
  ``SCI``, ``ERR`` and ``DQ``).
* ``ExposureCleaner(...).run(remove_inputs=True)``: each ``rateints`` file is
  deleted as soon as it is no longer needed (after the next segment, which
  borrows integrations from it, is cleaned). The info file is rewritten after
  every segment, so the products on disk stay consistent if the run stops.
  Re-cleaning then requires re-running Stage 1.
* ``SpectralExtractor.run(keep_segments=False)`` /
  ``Photometry.run(keep_segments=False)``: the per-segment spectra are deleted
  after they are combined (the combined file holds the same data).

The cleaned cubes (``*_cleaned.fits``) are the input of the extraction; keep
them while extraction settings are explored.

Times
-----

``CubeCleaner.times`` follow the jwst ``INT_TIMES`` convention
(BJD_TDB - 2400000.5); ``CubeCleaner.bjd`` gives full BJD_TDB.

Default recipes
---------------

========================  =============================  ===========================
Mode                      Group-level background / 1/f   Notes
========================  =============================  ===========================
NIRSpec (all gratings)    column median, trace masked    dark skipped
NIRISS SOSS               column, difference-image       dark applied
NIRCam F444W / F322W2     row, readout-time model with   side reference pixels used
                          a common mode across
                          amplifiers (background pixels
                          only)
MIRI LRS / imaging / MRS  none                           emicorr, lastframe, reset,
                                                         dark; firstframe, rscd and
                                                         refpix skipped (as the
                                                         official TSO pipeline)
========================  =============================  ===========================

MIRI MRS exposures have one file per detector (``MIRIFUSHORT``: channels 1
and 2, ``MIRIFULONG``: channels 3 and 4) with the same number of
integrations: choose one with ``Stage1(..., exposure='mirifushort')``. Stage 2
then writes, besides the wavelength, the along-slice and across-slice sky
coordinates (``ALPHA``, ``BETA``, arcsec) and the slice number (``SLICE``,
``100 * channel + slice``, 0 in the gaps between slices) of every pixel; the
cleaning uses the slice map for its masks and carries the maps to the
extraction.

Jump detection is ``temporal_jump`` (window 11 integrations, 10 sigma) for
all modes; the standard ``jump`` step can be enabled instead with
``s1.set('jump', skip=False); s1.set('temporal_jump', skip=True)``.

The tests behind these defaults are shown in the tutorials: NIRSpec/PRISM
saturation and 1/f in :doc:`../tutorials/wasp39b_prism`, the NIRCam 1/f
correction (and why the trace wings are not used) in
:doc:`../tutorials/wasp39b_nircam`, and the MIRI recipe in
:doc:`../tutorials/wasp43b_miri_lrs` and :doc:`../tutorials/gj3929b_miri_f1500w`.
