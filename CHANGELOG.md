# Changelog

All notable changes to OpenFlo are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Analyze > 3D plot.** Three channels of one sample, or the three
  components of a 3D embedding, as a cloud you turn: drag to rotate, scroll
  to zoom (a touchpad's small scrolls zoom by their share of a wheel
  notch), Reset view and Front (X/Y). Each axis uses the 2D plot's own
  scale (log, logicle, symlog, linear, and a set axis range; a range end a
  log axis cannot show, such as 0, is autoscaled as the 2D plot does), so
  the front view is the 2D plot of X against Y. Draws what the main plot shows, every
  event, or one gate; at most 200,000 events, a random subset picked with a
  seed and said under the plot. Color by 3D density, a channel, a cluster
  column or a gate. Save PNG, and save one full turn (36 or 72 frames,
  about six seconds) as a looping GIF, or as an MP4 when ffmpeg is
  installed: frames are written as they are drawn, at most 1,280 pixels
  on the long side, and a file already there is replaced only once the
  new one is whole.
- **3D UMAP.** The Cluster dialog's UMAP gains a Components box (2 or 3).
  A 3-component run writes UMAP1-UMAP3, records the count in the audit
  trail and the saved session, and opens the 3D plot on the embedding,
  colored by cluster. `openflo-run --umap-components 3` makes each group's
  UMAP 3D and also writes `<group>_umap3d.gif` (one turn, colored by
  cluster) and `<group>_umap3d.csv` (UMAP1-UMAP3 per event). Other
  embeddings stay 2D.
- **Phone 3D view.** The phone app's plot gains a 3D view button: three
  channels as a cloud you turn with one finger and pinch to zoom, with
  Reset and Front (X/Y), each axis on the 2D plot's scale over the
  sample's whole range. Dots are colored by 3D density with the desktop's
  smoothing (the same numpy code, no SciPy). At most 100,000 events on
  Android and 50,000 on iPhone, a seeded random subset said under the view.
  Save GIF saves one full turn (of the channels picked, once loaded); the
  view holds still while it is made, and fits the screen again when it
  turns. If the phone takes the graphics back (the app in the background),
  the view draws itself again when they return.

### Changed
- **PhenoGraph clusters at most 200,000 events per sample by default**, as
  Leiden does; every other event gets the cluster of its nearest
  clustered event. Uncapped, a sample of about a million events needed
  several GB on one core and could freeze an 8 GB computer. Applies to the
  Cluster dialog, `openflo-run` (`--max-events 0` now means each method's
  own cap; a number above the largest sample clusters every event) and
  `FlowSample.cluster` (`max_events=None` clusters every event). Samples
  of 200,000 events or fewer cluster exactly as before.
- **Cluster dialog: Events / sample.** Full is now Default (each method's
  own cap) and All events clusters every event. Before a PhenoGraph or
  Leiden run of more events in one sample than its default, or of more
  than free memory holds, the dialog asks first and says about how much
  memory it needs. A Cancel clustering button beside the busy bar stops a
  run after the step it is on; samples already clustered keep their
  clusters, and a PhenoGraph sample stopped part way is left unchanged.
- **Leiden uses the fast graph by default** (each cell linked only to its
  own nearest neighbors, as PhenoGraph does). The older graph linked every
  pair of cells sharing a neighbor and needed about 21 GB at Leiden's own
  200,000-event default; the fast graph needs about 2.4 GB there and runs
  6-9x faster, but Leiden's clusters differ from earlier runs. Turn Fast
  graph off (Cluster dialog, Pipeline panel), pass `--no-fast-graph` to
  `openflo-run` or `fast_graph=False` to `FlowSample.run_leiden` /
  `run_louvain` to get the older graph; a saved Pipeline run config keeps
  the setting it was saved with.
- **Pipeline 'max ev' 0** (every event) still has PhenoGraph and Leiden
  partition at most 200,000 events of a run unit and give the rest their
  nearest partitioned event's cluster, as the Cluster dialog's Default does.
- **Main window controls regrouped.** Above the plot, Display and the
  downsampling settings (Downsample, Max points, Show cleaned-out events)
  are now two dropdowns on the Mode row, so the control bar is one row
  shorter and the plot taller; the gate tools are one button group. Undo
  and Redo sit beside the Help menu. The Samples & Gates panel has Add and
  Remove dropdowns on one row, and its buttons are a 3 x 3 grid without
  Delete all (still in Edit > Delete all gates and the sample right-click
  Remove menu). Max points takes a typed value through Events > Custom….
- **CytoNorm batch normalization (`CytoNorm`).** The quantile target is now
  the element-wise mean of per-batch quantiles (`goal="mean"`) rather than
  pooled-event quantiles, preventing bimodal distortion on shifted unimodal
  populations. Values beyond the fitted quantile knots now extrapolate with
  a slope-1 constant boundary shift instead of clamping flat, and
  `CytoNorm.qc()` measures batch spread directly against the mean-quantile
  goal.
- **Cell-cycle singlet gating (`FlowSample.cell_cycle_model`).** Pulse-width
  channels (`-W` / `WIDTH`) now gate singlets on a constant pulse-width band
  around the median width instead of the `A/W` ratio (which discarded G2/M
  singlets and kept G1-G1 doublets). Pulse-height channels (`-H`) continue
  gating on `A/H`.
- **Shared clustering nearest-neighbor assignment (`shared_cluster_labels`).**
  When pooled events exceed the clustering cap, 1-NN assignment now queries
  only the area (`-A`) channels selected by `default_cluster_channels`,
  excluding fluorescence `-H` and `-W` channels from the KDTree.
- **Spectral bead controls (`build_reference_spectra`).** Single-stain bead
  controls (`beads=True`) no longer subtract cellular autofluorescence when
  building their reference spectrum, while retaining the unstained
  `Autofluorescence` endmember for cellular unmixing.
- **Acquisition QC flow-rate outlier threshold (`AcquisitionQC`).** Flow-rate
  MAD outlier detection now scales MAD by the normal consistency factor
  (`1.4826`) so the configured threshold matches standard deviations.
- **Spreadsheet formula neutralization (`table_export`).** Text cells
  starting with spreadsheet formula triggers (`=`, `+`, `-`, `@`, tab, or
  carriage return) are now prefixed with a leading apostrophe in CSV and
  Excel exports while preserving numeric values and signed numeric strings.

### Fixed
- **Projects open again without unpacking again.** Opening a project
  archive a second time unpacked every FCS file again into a new
  "<name> (2)" folder: minutes for a big project on a USB stick. A copy
  unpacked before is now reused (asked about when its session was saved
  since); an archive on a removable drive unpacks to the internal
  ~/.openflo/projects folder; the status line counts the megabytes.
- **A session finds the samples of the project it came from.** A session
  copied next to its project (unpacked, or as the archive) on another drive
  or computer now loads its samples from that project instead of listing
  them as missing, when they are shown to be the same recordings: a
  session now saves each raw file's identity (its size and a hash of its
  header), and an older session's samples are checked by the data digest
  saved with their numbers. Files that only share a name (instruments reuse file names every
  day) are never loaded on their own: the missing-files question names the
  projects holding them and the user picks.
- **Mobile/Document compensation persistence.** Toggling compensation with
  `Document.set_compensation` and saving a session now writes a fresh data
  sidecar instead of copying stale pre-change sidecar bytes, preventing
  double compensation after reopening.
- **GPU compensation precision.** CuPy and PyTorch GPU compensation
  providers now return `float64` arrays instead of casting back to integer
  FCS input dtypes, preventing integer wraparound on negative compensated
  values.
- **Core FCS, compensation, gating, and statistics.**
  - `optimize_compensation` now decodes FCS `$PnE` log amplification and
    `$PnG` gain keywords (with missing-`$PnR` fallback) rather than reading
    raw integer events.
  - Space-padded `$PnN` channel names are stripped on load so `$SPILL` and
    `$SPILLOVER` matching succeeds.
  - `FlowSample.recompensate` strips metadata keys from guessed transform
    specs instead of raising `TypeError`, and compensation isolates `NaN`
    values in one detector from blanking uncoupled channels.
  - `FlowSample._evaluate_gate_on` now evaluates polygons in `float64` and
    honors imported FlowJo curved `edge_axes`, matching interactive gating.
  - `population_stats` fills missing keys from `DEFAULT_STAT_FORMS` when
    given a partial `stat_forms` dict.
  - Quadrant gate dragging resolves corners geometrically rather than by
    label substrings, so renamed or imported quadrants move cleanly.
  - FlowJo `.wsp` export omits descendants of non-exportable filtering
    gates (`autoclean`, cluster, category) instead of re-parenting them
    under root, and notes omitted gates in the export summary; `.wsp` import
    maps `-INF` bounds to negative sentinels.
  - `diffexp.marker_expression` omits samples missing `label_col` instead of
    summarizing all events; `_rm_anova` centers within subjects so identical
    groups yield `p = 1.0` instead of `F = inf, p = 0.0`; `pair_key` strips
    `.fcs`/`.lmd` extensions and removes group tokens at alphanumeric
    boundaries only (so `D1_Stim` and `D1_Ctrl` still pair, but `D1Stim` and
    `D1Ctrl`, with no separator, no longer do); `fcs_timestep` returns `None` when `$BTIM` equals
    `$ETIM`; auto-clean viability detection reads `$PnS` channel labels;
    TriMAP runs use a scoped NumPy RNG seed; HTML report tables render
    `NaN`/`None` values as `NA`.
  - `table_export` detects locale decimal separators without calling
    non-thread-safe `locale.setlocale`, sanitizes `pd.MultiIndex` levels and
    level names, and `csvs_to_workbook` reads semicolon-delimited locale CSVs
    cleanly.
  - Hardened XML entity guards across DiVa, Gating-ML, `.wsp` import, and
    `.wsp` export using streaming expat prolog scanning (covering UTF-16 and
    `>1 MiB` prologs); project archive manifest reading now stream-caps reads
    and reports corrupt zip entries as `ProjectArchiveError`; unnamed cyclic
    boolean gates no longer hit `RecursionError` in `_gate_base_identity`.
  - Debarcoding second-pass scaling (`debarcode`) skips empty or low-separation
    noise slots instead of amplifying debris into false positives; Gating-ML
    transform import/export validates required finite parameters and domains
    eagerly and ignores `<custom_info>` children inside `<transformation>`.
  - Compliance records now bind signature metadata (`signer`, `meaning`,
    `time`, `manifest_sha256`) with `signature_sha256`, detect unhashed files
    fail-closed, support verifying against explicit audit entries, and reject
    malformed records cleanly; provenance manifests derive real `FlowSample`
    event counts from `len(sample.data)`, list cytometry/clustering package
    versions, populate session parameters and timestamps in `MethodsWindow`,
    and record manual compensation and non-logicle transforms in the Methods
    paragraph.
- **Desktop dark/midnight UI and responsiveness.**
  - Styled hover, pressed, selected, and disabled ttk states across buttons,
    menubuttons, entries, comboboxes, spinboxes, scales, and scrollbars in
    dark and midnight themes; live theme switches now recolor existing
    `tk.Menu` dropdowns, `Text`/`Listbox` selections, and `TCombobox`
    popdowns without a restart.
  - Re-themed secondary analysis figures (`ui_batch_normalize`,
    `ui_mass_cytometry`, `ui_polyfunction`, `ui_run_compare`, `ui_refit`)
    after `fig.clear()` and colored Matplotlib legend titles in dark and
    midnight modes; `White` and `Translucent` figure exports and HTML report
    plots temporarily recolor dark figures light and restore the dark preview
    afterward.
  - Multi-monitor dialog clamping no longer pulls windows on secondary
    monitors back onto the primary monitor; slider drags coalesce into one
    undo checkpoint per gesture; closing the Voltage dialog mid-run no
    longer leaks the busy counter; main scatter plots rasterize cleanly and
    clip continuous marker color scales to the 0.5-99.5th percentiles.
  - Made tall dialogs (`_edit_autoclean_params`, `SpectralUnmixDialog`,
    `OptimizeCompensationDialog`, `ItemDialog`, `LayerColorsDialog`) resizable
    with scrollable bodies and pinned bottom action buttons.
  - Background workers for HTML report export, FlowJo `.wsp` export,
    clustering, transform changes, and population FCS export now snapshot
    editor state and channel labels on the Tk thread before running off-thread;
    `async_task._alive` returns `False` on `TclError`, `BusyStrip` guards
    `<Destroy>`, and workspace Cancel terminates process trees asynchronously
    without blocking the Tk thread.
  - Color-blind safe colors now apply consistently to label scatter plots,
    3D viewer gates/clusters, and Quick Preview (while layout panels keep each
    gate's own color for both outlines and labels); `FlowSample.plot(color_by='cluster')`,
    `FlowExperiment.compare_conditions`, and `cli_plots.save_group_pair_scatters`
    honor `default_palette()` with discrete colors and gray unclassified noise.
- **Mobile app and Document RPC.**
  - Enforced `max_events` caps across `open_session` (including `.npz` and
    `.csv` sidecars) and `import_wsp`; recorded gate, template,
    compensation, sample-removal, and channel-label edits in `Document`
    session audit trails.
  - Rejected in-flight and future worker bridge promises immediately if the
    Pyodide Web Worker crashes or throws after initialization, and darkened
    mobile dark-mode accent button text and light-mode colorblind-safe gate
    colors to meet WCAG AA contrast.
  - Confined Android Play Billing flow launch to the UI thread with atomic
    callback completion and connection teardown on plugin destroy; reopened
    evicted IndexedDB handles automatically on `onclose`/`InvalidStateError`;
    cleaned up Pyodide MEMFS exports, failed uploads, Gating-ML staging files,
    and reset/empty snapshot folders.
- **In-app updater.** Pinned `pip` updates to the reported release tag and
  allowed clean single-commit orphan public-mirror checkouts to update
  without failing fast-forward checks.

## [3.1.1] - 2026-11-19

### Fixed
- **Windows installer.** 3.1.1 is the first release with a Windows
  installer (OpenFlo-Setup-3.1.1.exe). 3.1.0's installer build stopped
  before making it. The app itself is the same as 3.1.0.
- The installer build now installs the Python packages it needs
  (packaging, numpy, pillow) at requirements.txt's pins, and a test
  checks the build workflow and the build script stay in step.

If you are coming from 3.0.0, everything new is in 3.1.0's notes: press
Full changelog below.

## [3.1.0] - 2026-11-19

### Added
- **FlowJo workspace export brings its FCS files.** File > Export >
  FlowJo workspace now copies each sample's FCS file into the folder the
  .wsp is saved in, and the workspace names each file relative to itself,
  so that folder opens in FlowJo on another computer. On by default; File >
  Export > Copy FCS files with FlowJo workspace turns it off (the workspace
  then points at the original files, as before). Originals are only read; a
  file of the same name already in that folder is never overwritten (the
  copy becomes 'x (2).fcs'); a sample whose FCS file cannot be found is
  listed in a warning, and its gates are still written.
- **File > Close session and File > New window.** Close session closes
  the window's session (after the same Save / Don't save / Cancel offer
  Open session makes) and leaves the window empty for the next set of
  samples, letting go of the session file so another window can open it.
  New window (Ctrl+N) starts another OpenFlo beside this one, empty and
  without the resume offer, so two sessions can be worked on side by side;
  each keeps its own autosave and session lock.
- **Go to a gate's plot.** Double-clicking a gate's name in the gate list,
  or right-clicking it and choosing Go to gate's plot, switches the plot to
  that gate's channels (from a histogram to pseudocolor for a 2-D gate) and
  shows its sample, so the gate is drawn; a zoom that cuts part of the gate
  off goes back to the full view. Selecting a gate still leaves the plot as
  it is. Boolean and auto-clean gates have no plot of their own (an
  auto-clean gate's double-click still opens its settings).
- **Phone: anonymous usage counts, off unless turned on.** After the
  tutorial the phone app asks once whether to share anonymous usage counts
  (No thanks and Yes look alike; Back means no). When on, it counts a short
  fixed list of things (file kinds opened, exports, ad moments, the ad-free
  purchase steps) per day and sends each finished day once to the OpenFlo
  website, with the app version, platform, OS major version, language and
  install month, and no id of any kind; file names, paths and anything
  typed are never counted. Settings can turn it off (deleting unsent
  counts), show exactly what would be sent, or clear it.
- **Nearby send (File > Nearby send…).** Sends a project, session, FCS file
  or FlowJo workspace to another computer or phone running OpenFlo on the
  same Wi-Fi, with no account and no internet: devices on the network are
  found by themselves (DNS-SD), the first send asks for a 6-digit code shown
  on the receiving device, and later sends between those two devices need no
  code. Files travel encrypted (P-256 key agreement, AES-256-GCM), are
  checked with SHA-256 before they are saved, never overwrite a file, and an
  interrupted send picks up where it stopped. Receiving is off until you
  turn it on, asks before each file, and stops after three wrong codes.
  Paired devices can be renamed or forgotten. Send by address covers
  networks that block discovery; only local-network addresses are taken.
  The phone apps follow. Adds the zeroconf and ifaddr packages.
- **ΔMFI and Stain Index in Statistics.** The MFI ratio row is now
  "Vs negative", with MFI ratio, ΔMFI and Stain index. ΔMFI is the
  population's median minus the negative's; the Stain Index is that
  difference over twice the negative's rSD (Maecker 2004), with the rSD in
  the form Preferences picks (its heading names a non-default form). The
  negative is either the same population in a control sample (FMO or
  unstained), as the MFI ratio used, or a negative gate in each row's own
  sample, as in an antibody titration. Cells are blank where the negative
  is missing or has no spread; a negative of under 100 events gets a
  warning in the status line. The voltage-titration tool computes its
  Stain Index with the same function.
- **Text size, colour-blind safe colours and high contrast (Preferences >
  Appearance).** Text size (Default, Large, Larger, Largest) adds 2, 4 or 6
  pt to the text in every window, menus and lists included, and tree rows
  grow with it. Color-blind safe colors draws the main window's gates that
  still have their automatic colour, backgating and density in Okabe-Ito
  colours and Viridis, and the Samples & Gates rows to match; each gate
  keeps its own colour underneath, and layouts and FlowJo or Gating-ML
  exports are unchanged. High contrast makes
  hints, headings and borders stronger (7:1 text) and draws gates twice as
  thick and solid. Export plot image and Copy plot save the main plot as it
  is shown under both. All three are off (Default) unless chosen. Window text
  also no longer shrinks to 8 or 7 pt in a narrow window: 9 pt is the
  smallest.
- **Phone app: accessibility.** A screen reader now hears what the plot
  shows (plot type, sample, population and its % of parent, both axes,
  events, gates shown and any highlight) instead of just "Plot", updated
  as the plot changes. Every button, choice and switch is at least 44 pt
  on iPhone and 48 dp on Android. Settings > Theme gains "As the phone",
  which follows the phone's dark theme and changes with it; Dark stays the
  default and a theme already chosen is kept.
- **BD Accuri C6 files open one sample per well.** Add FCS, a drop or a
  pasted path now takes a C6 software file (`.c6`, and the C6 Plus `.ci`
  and `.cfl`). Each well's FCS data in it becomes a sample named the way
  the C6 software names its own exports: the well, then the sample name
  (`A01 Tube 1`), made unique like any other sample. A saved session and
  a sample dropped on the workspace window reopen the same wells, even
  after the file gained wells. A FlowJo workspace exported from OpenFlo
  names the file; opened again, each sample goes back on its well when its
  event count (and name, if any) tells the wells apart, and the loading
  notes say so when it cannot. OpenFlo reads
  each well from a copy in its own cache folder and never writes next to
  your file. A file that is not an Accuri file, holds no FCS data or is
  oversized gets a plain message saying how to export FCS from the Accuri
  software instead. Wells of the plate that hold no events are left out,
  and the loading notes say how many. **Built from public descriptions of
  the format and checked against the C6 files published with two studies
  (on Zenodo); not yet tested on C6 Plus (`.ci`, `.cfl`) files**: if one
  does not open, export FCS from the Accuri software (File > Export ALL
  Samples as FCS).
  The command line's and the workspace batch's folder scans and the folder
  watch skip these files, and the phone app does not open them: open them
  in the editor. Named on the command line, one reads its first well, with
  a note.
- **FCS files holding several data sets open as one sample each.** Guava
  and easyCyte plate runs, Kaluza exports, and joined
  files can put several data sets in one FCS file. Before, only the first
  was loaded. Now opening such a file adds every data set as a sample of
  its own, named from the file name, sample number or tube name each one
  records when they all differ, else `<file> #1`, `#2` and so on. A saved
  session, a copy to another window, the compensation editor and the
  FlowJo export read the same data set again. The FlowJo workspace can
  only name the file, so the export warns that FlowJo may open another
  data set. Importing a workspace again (OpenFlo's or FlowJo's) puts each
  sample back on its own data set, matched by the event count and file or
  sample name the workspace records. A workspace sample no data set
  matches opens on the whole file with a note, and a second one on the
  same file is not imported, so it can never put its gates on another
  sample. Single-stain controls, a matrix taken from a file you pick and
  batch runs still read the first data set, and say so. A file whose
  next-data-set offset loops back or points past its end opens the data
  sets before that, with a note. A Beckman Coulter `.lmd` file opens as
  before. The phone app still opens the first data set, with a note.
- **Instrument files OpenFlo can't read now say how to get FCS from them.**
  MACSQuant `.mqd`, NovoExpress `.ncf`, Sony spectral `.sraw` and Attune
  CytPix `.acs` files are saved in the instrument's own format, which
  OpenFlo can't read. When you open, drop or paste one, or a folder that
  holds some, OpenFlo now shows one short message naming the program and
  how to export FCS from it (for example, "In MACSQuantify, export the data
  as FCS 3.1"), instead of a read error or skipping the file without a
  word. Chemometec cytometers also write `.acs`, so for that one the
  message says the file looks like an Attune file, and how to get FCS if it
  came from another program. A folder drop lists all such files in one
  message. `openflo-run`
  prints the same note for the folders it reads. A file is recognised by
  its name ending only, so a real FCS file opens whatever it is called.
- **A welcome and a short tour on the desktop's first launch.** The first
  time OpenFlo starts, a small window offers to open the sample, open your
  own files, or not show again. The sample is the phone tutorial's two
  made-up blood-like samples, a control and a treated one, 5,000 events
  each, already gated and compensated, so a gated plot shows at once. It
  ships inside OpenFlo and opens as a copy in your OpenFlo folder, so you
  can change it freely. A five-step tour then points at where to open
  files, pick a population, change the axes, draw a gate and export, with
  Back, Next and Close; it never blocks the editor. **Help > Getting
  started tour** and **Help > Open the sample data** bring both back.
  When OpenFlo offers to resume your last session, the welcome waits until
  you answer, and does not show at all if you resume it.
  `scripts/make_desktop_sample.py` writes the sample.
- **See what changed, and update the right way on any install.** When a
  newer version is found, the update offer now shows its release notes
  (shortened, with a Full release notes button); a version tagged without
  a GitHub release says so and links the changelog. OpenFlo set up with
  the Windows installer is not updated with pip: Update opens the release
  page, and running the new installer upgrades it in place. On the first
  start of a newer version, a What's new window shows that version's part
  of the changelog, an upgrade from 3.0.0 included (a fresh install shows
  nothing); Help > What's new
  opens it again. Preferences > Updates can turn off the update check at
  start, which stays on by default and never slows the start.
- **A Windows installer, so you no longer need to set up Python.**
  `OpenFlo-Setup-<version>.exe` installs OpenFlo with its own Python for
  your user account (no administrator rights), adds a Start-menu shortcut
  and an optional Desktop shortcut, and appears in Settings > Apps so you
  can remove it there. Running a newer installer replaces the old version
  in place; your settings are kept. If OpenFlo is open during an upgrade
  or an uninstall, you are asked to close it first, and nothing is removed
  until you do. OpenFlo starts in your home folder, so the first Add FCS
  or Open dialog opens there. It is not code-signed yet, so Windows may
  ask you to choose More info > Run anyway the first time.
- **A Privacy page in the Windows installer.** Before anything is
  installed, the installer shows the desktop part of the privacy policy,
  links to the whole policy and has a "Check for updates when OpenFlo
  starts" box, ticked by default. Unticking it turns the update check at
  start off until you turn it on again in Edit > Preferences > Updates; a
  silent install takes /NOUPDATECHECK for the same. Every package the
  installer ships is now pinned to an exact version in requirements.txt
  (cffi, pycparser, et-xmlfile and setuptools were not), and the build
  stops if one is not pinned or is not at its pinned version.
- **Redo, and removing a sample, on the phone.** Beside Undo (now the ↶
  button) is Redo (↷): it puts back the gate change last undone (a gate
  added, deleted, renamed, moved, combined or copied in), and Undo takes
  it back again. A new change clears Redo, as in any editor. Each sample
  in the list has a ✕ to remove it and its gates from the session, asked
  first; the file itself is not changed. The next sample is shown, or the
  welcome screen once none is left.
- **File info on the phone.** An ⓘ beside each opened sample shows its
  file's keywords as written in the file: a short summary (events,
  parameters, date and the others the file names), one row per channel
  (detector, and marker, voltage, gain and range where the file has them)
  and every keyword, with a Find box that narrows them by name or value.
  Back or Done closes it.
- **Full statistics on the phone.** The Statistics page now shows % of
  total beside % of parent, and the statistics you tick (median, mean and
  CV at first; also geometric mean, SD, robust SD, robust CV and MAD) for
  the plot's axes, every fluorescence channel or one channel you pick. It
  shows this sample or every open sample in one table (a sample without a
  channel is listed with that channel's cells empty). Each column is titled
  with its scale, as the CSV export titles it ("Median FL1-A (linear)").
  Export CSV is unchanged.
- **Beckman Coulter .lmd files open on the desktop.** List-mode files from
  Gallios, Navios and Kaluza (.lmd, in any case) now open from File > Open,
  drag and drop, a dropped or watched folder, pasted paths, the workspace's
  file pickers and batch folder, the command line's folder scans, and the
  compensation tools: Load matrix, and the single-stain control picker and
  folder of Optimize compensation. An .lmd file holds two copies of the
  data. OpenFlo reads the FCS 3.0 copy because it holds the full-resolution
  values; those values are raw, so when that copy carries no matrix OpenFlo
  reads ($SPILL or $SPILLOVER), a note says the sample is not compensated.
  When the FCS 3.0 copy cannot be read, the first (FCS 2.0) copy is loaded
  and a note says so. The instrument already compensated that copy, so
  OpenFlo does not compensate it again, and Optimize compensation skips it
  as a control. That holds after a session is saved and reopened (the
  session records which copy was loaded), in a batch run with a FlowJo
  workspace (the sample is skipped with a note), in the FlowJo comparison
  (its rows say "compensated by the instrument"), and in Concatenate (a
  joined sample that includes such a copy refuses a matrix, with a note
  when only some of its samples were compensated by the instrument). Still
  .fcs only: the voltage titration folder, the FMO
  folder, and the preview script's sample and FMO lookup.
- **Export a gated population as FCS on the phone.** A gate's menu has
  Export as FCS, and the sheet an Export FCS button for the population
  shown: the population's events are saved as a new FCS file (named for
  the sample and gate), with the source file's keywords and each
  channel's range, as the desktop's Export population as FCS does. A
  marker named on the phone is written as the channel's $PnS, also after
  the session is saved and reopened (the session's trail records the
  rename, as the desktop's does), and so is one renamed on the desktop.
- **Save as FlowJo workspace on the phone.** The samples list has Save as
  FlowJo workspace beside Save session: the open samples, their gates and
  compensation as a `.wsp` file, as the desktop's Export FlowJo .wsp
  writes it, except that each sample names its FCS file by name alone.
  Kept in the folder with those files, the workspace finds them there.
  Samples with no FCS file (opened from saved data alone) are left out and
  named; samples from different files of one name are named too.
- **A workspace naming its FCS files by name alone opens beside them.**
  Opening a `.wsp` whose samples name a file without a folder now looks
  for it beside the workspace, never in the folder OpenFlo runs from.
- **A sample to try in the phone tutorial.** The tutorial's Open a file
  step now opens a built-in sample (until now its button said "coming
  soon"): two made-up blood-like samples, a control and a treated one,
  15,000 events each, already gated (cells, singlets, live, monocytes, T
  cells with a CD4 / CD8 quadrant, CD69+, B and NK cells) and compensated
  as they open. The tutorial then moves on to the plot. Everything in it is
  synthetic; `mobile/scripts/make_sample.py` writes it.
- **Compare samples on one phone scatter.** On a scatter plot, Plot &
  gating has a new Overlay samples section: tick other open samples and
  their events are laid over this one, each sample in its own colour-blind
  safe colour, with a legend. Each sample shows its own copy of the
  population on screen (matched as the desktop matches populations across
  samples); a sample without it is left out and named under the plot. The
  dots are finer and see-through so overlapping samples mix, and are
  shared out so the plot draws about as many as one sample alone (at least
  1000 per sample). A sample that lacks one of the plot's channels is left
  out and named, and a highlight is off while samples are overlaid.
- **Boolean gates of Boolean gates, and changing one, on the desktop.**
  The Boolean gate dialog now offers Boolean gates too, so an AND / OR /
  NOT gate can combine other Boolean gates, as on the phone. A Boolean
  gate's right-click Edit menu has "Combined gates…", which opens the same
  dialog to change its AND / OR / NOT choice, its gates and its name. The
  gate itself and every gate resting on it are not offered, so it can
  never rest on itself. A gate it combined that was deleted is named there
  and left out on Save; one under an unconverted FlowJo ellipse (not
  offered) is kept. Ctrl+Z puts the gate back as it was.
- **Send a bug report or an idea from inside the app.** Help > Report a
  problem… (desktop) and Settings > Report a problem (phone) open a short
  form that sends the report to the developers through getopenflo.com, as
  a private report: no GitHub account needed. Only what you type is sent,
  with the app and its version. On the desktop, ticking **Attach the error
  report** adds the end of OpenFlo's error report, in which file paths
  (spaces and all), data file names, sample names, user names and emails
  are replaced by tokens; **Show what is sent** shows the exact text
  first, and the key to the tokens never leaves the computer. A report
  that cannot be sent keeps what you typed. On the phone a send gives up
  after 20 seconds without an answer.
- **Boolean gates of Boolean gates, and changing one, on the phone.**
  "Combine gates…" now offers Boolean gates too, so an AND / OR / NOT gate
  can combine other Boolean gates, as FlowJo nests them (the desktop
  already counted nested ones from a workspace, session or Gating-ML
  file). A Boolean gate's row in the gate list has a ⊕ button that opens
  it to change its AND / OR / NOT choice, its gates and its name; the gate
  itself and every gate resting on it are not offered, so it can never
  rest on itself. A gate it combined that was deleted is named there and
  left out on Save. Undo puts the gate back as it was, deleted gates and
  all.
- **Open a BD FACSDiva experiment (XML export) as a workspace.** Add FCS
  files and drag and drop take a FACSDiva `.xml` like a FlowJo `.wsp`:
  each tube becomes a sample with its gate tree (rectangle, polygon,
  interval, snap-to, quadrant, AND / OR / NOT gates), its compensation
  and its specimen as a group. Region coordinates are read on the plot
  scale FACSDiva drew them on (biexponential, log or linear) and their
  sides on the plot edge are open. A tube's FCS file is found by its
  name, else by the original name FACSDiva keeps in the file ($FIL), else
  by specimen and tube. A gate OpenFlo cannot read is left out and named,
  with the gates under it; a tube with compensation off is noted.
- **Open a whole project on the phone.** File > Export project archive now
  saves a `.flowproject` file: the session, its saved data and every FCS
  file, each FCS file packed small (its event values byte-shuffled, then
  deflated: about 15% smaller for full-precision floats and 45% for
  whole-number data, on generated files) and given back byte for byte.
  The phone app opens it from "+ Open file", from "Open with" or from
  Share, on Android and iPhone, and the
  samples come back with their gates and compensation as saved. Older
  `.zip` project archives still open on the desktop, and on the phone when
  picked in the app. The phone unpacks a project of up to its file-size
  cap (about 512 MB on Android, 256 MB on iPhone) straight from the file,
  never holding it twice in memory.
- **File > Expand project archive…** turns a `.flowproject` back into
  ordinary files in a folder you pick: every FCS file exactly as it was,
  the session, and a FlowJo `.wsp` of the samples' gates and compensation
  (the same writer as File > Export FlowJo .wsp), pointing at those files.
- **Safer project unpacking (desktop and phone).** A project archive is
  checked before anything is written: it must hold only a project's parts
  (manifest, session, saved data, FCS files) under safe names, no two
  names landing on one file, nothing encrypted, no more data than the file
  can hold (a zip bomb), and on the desktop no more than the disk has
  room for. A refused or damaged archive leaves nothing behind.
- **Gating-ML from Cytobank, and standard quadrant gates.** A Gating-ML
  2.0 file exported from Cytobank imports as its population tree (built
  from Cytobank's GateSets) with Cytobank's population names. A gate side
  or polygon drawn on the edge of Cytobank's plot scale takes in the
  events past that edge, as Cytobank counts them. A file-specific
  (tailored) gate, a population that uses a gate as its complement, and
  any gate no population uses are named in the import warnings. A
  Gating-ML `QuadrantGate` (from any program) reads as its quadrants,
  linked so they move together when each divider has one value.
- **Run templates: frozen reference clusters.** A FlowSOM run writes its
  map (`<label>_flowsom_map.json`). Save / Load > Freeze reference
  clusters… makes one finished run's map the template's reference: every
  later run gives each event the cluster of its nearest reference node
  instead of clustering again, so a cluster is the same population on
  every day, and each row's share of each reference cluster, on all its
  events (before the run's max-events cap), joins the run's population
  table as `<population> · Reference Cluster N`, so Run history compares
  clusters across days (a parent and its child from one file each keep
  their own shares). The run you freeze has no such rows until that day
  is run again.
  A run warns when more than 10% of its events lie farther from the
  reference than 95% of the reference run's events did (a population moved
  or appeared, or the instrument drifted), and refuses a channel that is
  missing or on another scale. Unfreeze takes the reference away. A
  saved recipe never carries the reference, and loading one keeps the
  workspace's own.
- **Run history window: compare a run template's runs.** Save / Load >
  Run history… opens the history of the template the workspace came from
  (or a `<template>_history` folder you pick). For a population and a
  statistic (Count, %Parent, %Total, a channel's Median or GeoMean) it
  plots one line per group, trial or sample over the experiment dates,
  each point the mean of that series' samples in that day's run, with a
  dashed line where the template changed. Below the plot: the across-run
  test, each run day one replicate and the days paired (paired t-test or
  repeated-measures ANOVA, as the Statistics window runs them), the
  within-run test of a chosen run, each sample one replicate, and each
  day whose detector voltages changed. Frequencies are tested on the logit
  scale, counts on log(1 + n), intensities on arcsinh. A day run again
  shows its newest run only; "Include superseded runs" plots the older
  runs too, each its own point named by its run (never averaged with the
  re-run), and the across-run test still uses each day's newest run.
  Export table…
  saves the plotted values as CSV; Save plot… a transparent PNG.
- **Run templates keep a run history.** A workspace built with New run
  from template runs into the template's history folder
  (`<template>_history` beside it, or `<template>_<hash>_history` under
  Preferences > Pipeline workspace > Run outputs, so two templates of one
  name never share a history). Each `run_<time>` folder gets a
  `run_info.json`: the template version (a hash of what the template
  does), the experiment date (the latest $DATE of the ticked files, so
  files carried over from an earlier day never move the run back onto
  it; else the day it ran; the final line says when the dates differ),
  each file, its slot and its detector voltages, and the GeoMean forms
  the population tables used. When the
  run ends, `history.csv` is rebuilt from every finished run's population
  tables, one row per run, sample and population, with the run, its
  experiment date, whether it is active and the template version first.
  Running a day again supersedes that day's earlier run (kept on disk,
  Active False); a cancelled run is never active. The final line says how
  many rows the history holds, and warns when the template, a detector's
  voltage or the GeoMean form changed since the previous day's run. The workspace
  keeps which template it came from through Save, Load and Undo.
- **Pipeline Workspace: run templates for a repeating experiment.**
  Save / Load > Save as run template keeps the workspace without its
  files: each group becomes a slot with a filename pattern (the words its
  samples share that not every sample shares, so a date or day word every
  file carries is left out), the populations its rows ran (gate chains),
  its comp beads or matrix override, FMO set and settings, and the run
  settings. New run
  from template takes a template and a day's FCS files, puts each file on
  the slot its name fits (the more specific pattern wins; a tie is left
  for the user), and shows the match first: each file's slot and what
  stops it running (fits no slot, fits two, lacks a channel the slot
  gates on, cannot be read). Load only and Load and run
  stay off until every file is ready or skipped. The day's workspace has
  one row per file and population, each reloaded from its own file (never
  an editor sample, so one template gives one answer) with the template's
  gates, put on the scales the gates were drawn on (the template keeps
  them; saving refuses a slot whose scales are unknown). A template
  carries no day's compensation matrix: each file is compensated with its
  own $SPILLOVER, unless its row or slot sets comp beads or a matrix. The
  preview shows each file's compensation, says when a file has no
  $SPILLOVER (it runs uncompensated), and says when only the slot with no
  pattern took a file. Its runs go in the template's run history.
  `FlowSample.fcs_channel_names` (was `_fcs_channel_names`) is public.
  `workspace_run.item_to_json` / `item_from_json` (the workspace row
  JSON helpers the template shares) lost their leading underscore; the
  old `workspace._item_to_json` / `_item_from_json` names still resolve,
  with a DeprecationWarning.
- **Pipeline Workspace runs write a population table.** Each run unit
  writes `<label>_population_stats.csv`: one row per member, its group,
  trial, sample and population (its gated population, or All events for a
  whole sample), Count, %Parent and %Total, then the Median and GeoMean of
  each scatter and fluorescence channel on its linear values, with the
  GeoMean form chosen in Preferences, as the Statistics window reports
  them. It is taken on every event, before the run's *max ev* subsample,
  and written before clustering, so a unit too small to cluster still
  reports its populations. Batch folder… does not write it.
- **Phone app: a tutorial.** On the first run the welcome screen offers a
  Tutorial (or Skip); Settings > Show the tutorial plays it again. Ten
  steps walk through opening a file, the plot, samples and gates, the plot
  and gating sheet, the axes, drawing a gate, the stats and Settings, each
  ringing what it describes (opening the sheet or the quick stats for it
  once a sample is shown, and putting the panels back after). Every step
  has Back, Next, Skip to end and Cancel; Android's Back cancels it.
  Finished, skipped or cancelled, it is not offered again. The Open a file
  step's "Open the sample" button is a placeholder, off and marked coming
  soon, until a built-in sample file ships.
- **Phone app: the ad-free unlock.** Settings > Remove ads sells monthly,
  yearly (two weeks free first) or once, at the store's own price, through
  Google Play or the App Store, with Restore purchases. The store account
  holds the purchase (no OpenFlo server); the phone asks its store at each
  start and return to the app and keeps the answer for offline use. Android
  checks each purchase's signature with the app's Play licence key when the
  build has it and acknowledges it; iOS takes only StoreKit's verified
  transactions. Signing in is never needed to buy. The product IDs are
  placeholders until the store products exist (mobile/README.md). The
  box says how subscriptions renew, where to cancel and the free trial's
  length (as the store gives it), with Manage subscription, Terms of Use
  and Privacy Policy links (the last two placeholders for now).
- **Phone app: ads at loading moments.** One full-screen ad (AdMob) may
  cover a loading moment the user starts: opening files picked in the app,
  or an export (whose save dialog waits for the ad to close). Files sent
  from another app open with no ad. At most one per 15 minutes, counted
  from when the last one closed (or showed, if the app was closed over
  it); never on
  the app's first start, during the tutorial, with a gate tool out or a gate
  being moved, and never waited for (only an ad already loaded shows; the
  work goes on behind it). Non-personalised ads, no tracking prompt;
  Google's consent form from the second start where the law asks for it,
  with "Ad privacy choices" in Settings. A phone with the ad-free unlock
  never starts the ad library. Google's test ads until a build is given the
  app's own AdMob IDs (mobile/README.md). The Android build moves to
  Kotlin 2.1, which the ad library needs.
- **Phone app: Gating-ML gates.** "+ Open file" takes a Gating-ML file
  (.xml) and offers to put its gates on the open samples, as the desktop's
  Apply template does: the samples to tick (the one shown ticked, Select
  all), Overwrite gates or Add to existing with the desktop's words for
  each, the same gates on each sample (moved to its scales, a boolean
  gate's operands followed), the desktop's status line, and the file's
  import notes with the samples lacking a channel its gates read. Undo on
  a sample puts its own gates back; Back and Escape close the dialog. The
  per-sample steps and the words moved to core `template_apply`, which the
  desktop now uses too.
- **Android app: Back closes what is open.** Android's Back (the button or
  the edge swipe) closes the top thing over the plot, one per press: the
  import notes, the Settings page, a workspace or session waiting for its data files, the
  axis sheet, a gate's menu, a gate being moved or a copy being placed
  (cancelled, as Cancel does), a drawing tool (put down), the stats panel,
  then the bottom sheet. With nothing open it puts the app in the
  background, as Home does, so the work stays open. Escape on a keyboard
  closes the same things but never leaves the app. Uses @capacitor/app.
- **Phone app: boolean gates.** "Combine gates…" in the samples list
  makes a gate from the shown sample's gates with AND, OR or NOT, as the
  desktop's Boolean gate dialog does: the same three choices and what each
  keeps, the same gates offered (not boolean gates, nor a FlowJo ellipse
  that was not converted or anything under it), a name like "AND (2)" when
  none is typed, and the new gate at the top of the tree. Undo takes it
  back; Back and Escape close the dialog. Deleting a gate a boolean gate
  combines now says, in the desktop's words, that the boolean gate selects
  nothing; Undo puts the gate back and points the boolean gate at it again.
- **Phone app: Import notes.** Opening a FlowJo workspace now lists
  what the import says, in the desktop's load-note words: samples whose
  file was not found, found more than once, or has another event count
  than the workspace records, each sample's own load warnings (a matrix
  that could not be used, a channel named twice), populations with a gate
  type OpenFlo cannot read (left out with those under them), ellipses that
  could not be converted, gates FlowJo evaluates on an uncompensated
  parameter, and samples in several groups; plus one note per boolean gate
  built on an unconverted ellipse (the desktop says this on its status
  line). A session's notes (missing data files, saved data not used, load
  warnings) are listed the same way. The list opens with the file and
  again from the drawer's Import notes button; the status line counts the
  notes. Before, the phone named only missing and duplicate file names.
- **iPhone app: a tap you can feel.** A long press that opens a gate's
  menu, and a gate added or moved, now give the system's tap on iPhone, as
  Android's buzz does (iPhone's web view has no vibrate; the native plugin
  plays it).
- **iPhone app: Sign in with Apple keeps the name and email after sign-out.**
  Apple sends them only on the first sign-in, so the app keeps them on the
  phone (never sent anywhere; gone when the app is deleted) and a later
  sign-in still shows them. mobile/README.md now has the iPhone sign-in
  setup.
- **Phone app: compensation for this sample or all open samples.** Under
  the compensation switch in the Plot & gating sheet, "Apply to" picks
  which samples the switch turns on or off: This sample (the default, as
  before) or All open. Each sample turned on uses its own file's spillover
  matrix; the status line counts the samples switched and names any that
  gained events with a value that cannot be shown, or that were not
  switched (those with no spillover matrix named together). Turning
  compensation off now asks first when a sample has a matrix from a
  workspace or session: off drops it, and on again applies the file's own
  spillover matrix (so gate counts can change) or none. A sample shown
  while All open is still switching is shown as the switch leaves it. At
  320 px with 200% text the section no longer runs past the screen edge.
- **Phone app: high contrast, colour-blind safe colours and new defaults
  on the Settings page.** High contrast draws thicker gate lines, bolder
  text and solid panels instead of see-through ones; Color-blind safe
  colors draws the density in viridis instead of turbo, gates in
  vermillion and a highlighted population in blue (Okabe and Ito), with
  each gate line laid on a line of the background's colour. Each follows
  the phone's own accessibility setting (Android: contrast level, high
  contrast text, colour correction; iOS: Increase Contrast, Differentiate
  Without Color) unless turned on or off. Also new: the scale fluorescence
  channels start on (Logicle as before, or Arcsinh, Log, Linear), the
  histogram's first Y mode, and how many changes Undo keeps per sample (50
  as before, or 20, 100, 200).
- **Phone app: the axis sheet.** Each axis is a chip in the Plot & gating
  sheet naming its channel and scale; a tap opens a sheet over the bottom
  of the screen, the plot still in view, with every channel (its marker
  beside the detector), the scale picker (Linear, Log, Logicle, Arcsinh)
  with what each is for, and the logicle width or arcsinh cofactor behind a
  button, with the desktop axis dialog's range, default and tip. The pencil
  beside a channel names its marker for every open sample; a saved session
  keeps the name (`Document.set_channel_label`). The sheet stays shut while
  a gate is moved or a copy placed.
- **Phone app: a gate's menu, zoom to gate, move, resize and duplicate.**
  Hold a finger on a gate for its menu: Zoom to gate, Move / resize,
  Duplicate, Rename, Show inside, Stats and Delete. A double tap on a gate
  zooms to it (again: the whole plot). Move drags the gate on the plot's
  axes as shown, with square handles on its corners, a polygon's points, a
  range's ends or a quadrant's lines, its share of its parent counted as it
  goes, and Done or Cancel; sides that did not move keep their stored
  values exactly. Duplicate puts a copy beside the gate, under the same
  parent, to drag into place. Each is one Undo step.
- **Phone app: pinch zoom on the plots.** Spread or pinch two fingers to
  zoom a scatter in or out (up to 50 times on each axis) and move them
  together to pan; a histogram zooms along its x axis only. A chip at the
  plot's top left shows the zoom and resets it, as does a double tap on the
  plot with no tool chosen, and a small map in the lower right corner shows
  where you are. Zoom is view only: gates and numbers do not change, a gate
  drawn while zoomed lands where you drew it, and a saved image is the
  zoomed plot without the map. With a gate tool chosen, a second finger
  that moves pinches; one that rests while the first draws is still
  ignored. The zoom is kept while the same plot is redrawn and starts over
  on another sample, plot type, channel or scale.
- **Phone app: trace a polygon gate with one finger, and an Ellipse tool.**
  With Polygon chosen, hold a finger down and draw around the cells: when
  it lifts, the path is kept to its corners (bends of more than 3 pixels)
  and the gate closes. Tapping corners works as before, and a trace after
  tapped corners adds its corners and closes when it comes back to the
  first one. A second finger on the plot while drawing is ignored. The new
  Ellipse tool makes the ellipse inscribed in the box you drag out in the
  data's stored values, as an ellipsoid gate exactly as the desktop's
  ellipse tool makes it; on a log or logicle axis that region is lopsided,
  and the drag preview traces it there, as the desktop's does.
- **Sign in with Apple on the Android app**, on the phone only: the app
  opens Apple's sign-in page in a browser tab; Apple's answer comes back
  through a one-file static return page (`mobile/apple-return/index.html`,
  to go on the OpenFlo website) on the app's own link, and the app checks
  it there (state, nonce, Apple's RS256 signature from Apple's published
  keys, issuer, audience, expiry). Without a server Apple gives no name or
  email, so the drawer says "Signed in with Apple". The Services ID and the
  return page address come from Gradle properties or environment variables
  and are never committed; without them the app says sign-in is not set up.
- **A vial label reader as a Tk-free library module**, for the coming
  "Label channels from vial labels" dialog and phone scanner.
  `openflo.vial_label.parse_vial_label` reads the marker (CD numbers by
  pattern plus the common non-CD markers listed in the new
  `openflo.marker_catalog`, Greek letters kept), the
  fluor (every `fluor_catalog.FLUOR_SPECTRA` entry, with the vendors' long
  forms, aliases, registered and trademark signs, and a tandem never read as
  its donor or its acceptor alone: a tandem the catalogue does not list,
  joined by a space, '/', '-' or an en dash, is reported as not catalogued),
  the target species, clone, catalog number and lot from a
  vial's printed text. `primary_detector` picks the detector that reads the
  fluor from the panel check's spectral model, with a runner-up;
  `detectors_from_names` builds detectors from FCS names that spell a
  filter ('B530/30-A', or '488-530/30' when the number is near a known
  laser line and not glued to letters) or from the file's $PnL / $PnF
  (`fcs_optics`; with a repeated $PnN the first parameter's keywords are
  kept); and
  `assign` maps a panel of vials to `{detector: marker}`, flagging two vials
  on one detector, fluors no detector reads, and labels missing a marker or
  a catalogued fluor.
  **Tools > Panel & instrument QC > Label channels from vial labels…** uses
  it on the desktop: paste the text of a panel's vials (one per line, or
  blocks separated by a blank line) and a table shows each vial's marker,
  fluor, the channel picked for it from the sample's own detector names or
  $PnL / $PnF, and what needs you (two vials on one channel, with the
  runner-up offered; a fluor not readable here or not catalogued; no
  marker). Markers and channels can be changed per vial, and a channel the
  file does not describe is picked by hand; with no channel described, a
  generic instrument only suggests the laser and filter. Apply sets the
  labels for the session (plots, axis and gate names, statistics and their
  CSV exports, and saved with it; a population's FCS export still writes
  each file's own $PnS, as before),
  one Undo reverses it, and "Revert to the file's labels" puts back the
  file's $PnS.
- **The transform and gating core runs without FlowUtils**, for platforms
  where it cannot be installed (a browser runtime). There, logicle and
  hyperlog (both directions) and the polygon gate test use numpy ports of
  FlowUtils' own code. The polygon test gives the same answer on every
  point, boundary points included. The transforms match to 1-2 ulp on
  realistic scales (4.4e-16 of scale at most over 300 random scales); at
  pathological settings (M <= 1, W near M/2, values far above T) a 1-ulp
  difference can change which inputs fail to converge and read -1 (62 of
  26,000 hyperlog inputs at M=0.5, W=0.1). The ellipsoid gate test is not a
  port: without FlowUtils it uses the existing numpy quadratic form, which
  can differ from FlowUtils on points exactly on the boundary. Where
  FlowUtils is installed nothing changes, and a broken FlowUtils install
  still fails loudly rather than switching to the ports. A polygon gate no
  longer falls back to matplotlib's boundary rule.
- **Sample loading and gate-set rules as Tk-free library functions.**
  `openflo.sample_prep.prepare_fcs_sample` prepares a raw FCS file as the
  gate editor's loader does (acquisition QC, the staged or the file's own
  compensation, the default transform, labels), taking its settings as
  arguments; `openflo.gate_store` adds, replaces and removes gates in a
  sample's gate set (ids, parents, the one-threshold-per-channel rule,
  deleting a gate's children with it). The editor now calls these, so a
  file opens and a gate tree changes the same way without the GUI. No
  numbers change. `FlowSample.manual_compensate` takes an optional
  `source`, recorded as where the matrix came from.
- **Opening a session and importing a FlowJo workspace as Tk-free library
  functions.** `openflo.session_open.plan_session` works out, per sample of
  a saved session, which file to read (the processed sidecar, else the raw
  FCS by its saved path, its path relative to the session, or its name in
  the session folder), how to prepare it (matrix, QC), what to restore on
  it (gates, group, records) and which samples are missing and are kept so
  a save does not drop them; `rescaled_gates` moves saved gates onto the
  units a sample reopened on. `openflo.wsp_open.plan_wsp` reads a workspace
  into one record per sample found (gates, axes, groups, own matrix), with
  the file locator passed in, and raises `WspUnreadable` (a `WspParseError`)
  when the workspace cannot be read; `gates_on_sample` puts imported gates on a
  sample's stored units and names those on an uncompensated parameter, and
  `openflo.gate_store.install_gates` adds a gate list with fresh ids, its
  parents and boolean operands remapped. The gate editor opens sessions and
  workspaces through these, so the same files open the same way without the
  GUI. Five session-restore notes now go to the log (`logging`, level
  WARNING) instead of standard output, with the same text: a sidecar pointer
  outside the session folder ignored, a `rel_path` resolving outside the
  session folder, and a sample's transform record, stat axes or model record
  (cell-cycle, FlowSOM, spectral unmix) ignored as unreadable. `plan_wsp`'s
  locator is an object with `find(uri)` or a plain function of the uri.

- **`Document.histogram` and `Document.overlays`, for plots off the
  desktop.** `histogram` bins one channel of a population on a display
  scale (float32 counts, float64 edges, the axis spanning the whole sample
  as `density` does). `overlays` gives the outlines of the gates drawn on a
  plot of one or two channels on its display axes: a rectangle, polygon or
  ellipse as points with each edge followed through the display scales, so
  the outline holds the gate's events on any scale; a threshold or interval
  as a band on its axis; an open side just past the data; a quadrant's gates
  carry their `quad_set`. Both can be named
  through `document_rpc`.
- **`Document.density_events` and highlighted populations.**
  `density_events` gives a population's events (subsampled to at most
  `max_events`) on a plot's display axes, each with its density colour as
  the desktop's pseudocolor plot computes it (256-bin grid, the same
  Gaussian smoothing, gamma 0.4), densest last, without SciPy
  (`density.event_density_numpy`, within 1% of the SciPy version). With
  `highlight`, it and `histogram` also give that gate's events (backgating,
  as the desktop's "Backgate (show on plot)"). Both can be named through
  `document_rpc`.
- **`openflo.app_icon`.** OpenFlo's mark (the desktop window icon, same
  pixels) as a Tk-free module, so the phone apps' launcher icons and splash
  screens are drawn from it (`mobile/scripts/make_icons.py`).
- **`Document.export_stats_csv`.** Every loaded sample's populations with
  their counts, %Parent, %Total and channel statistics, written as the CSV
  the editor's Statistics window exports for a plain sample (headings name
  each statistic's scale, and a GeoMean the FlowJo axis it was taken on,
  through one helper both use, `gating.stat_column_heading`; a population
  that cannot be computed reads NA). The phone app's
  Stats page exports it, and its plot as a PNG, each saved as a new file.
- **`Document.data_files`.** The data files an OpenFlo session or FlowJo
  workspace names, and whether opening it now would find each one, by the
  same lookup the open uses. The phone app opens a session or workspace
  with it: the files it names are picked (in the same pick or later),
  copied beside it, and listed found or not; it opens once all are there,
  or when asked, naming the samples left out.
- **The phone app has a Settings page** (⚙ in the top bar, in place of the
  light/dark toggle): the theme; how many dots a scatter draws (10,000,
  50,000 (the default), 100,000 or every event, with a note that every
  event can be slow on big files; drawing only, gates, counts and stats
  always use every event; the plot's note says how many were drawn when
  fewer than the population); and the stats CSV's separator: commas and
  decimal points (the default), or semicolons and decimal commas as Excel
  reads a CSV where the decimal mark is a comma, written with a byte-order
  mark (`Document.export_stats_csv(separator=';')`,
  `table_export.SEMICOLON_STYLE`; not offered in the desktop's
  Preferences, whose "this computer's separator" style covers it). Each
  choice is remembered on the phone.
- **The phone app saves its session.** "Save session" (in the samples list)
  writes every sample and its gates as an OpenFlo session, a new file
  through the save picker; it names each FCS file, so it reopens, on the
  phone or the desktop, from the folder that holds them. The Android app
  clears the copies of opened files an earlier run left when it starts.
- **Sign in with Google in the Android app**, on the device only: Android's
  Credential Manager gives the account's name and email to show; OpenFlo
  sends nothing and has no server, and only Google's own sign-in is used.
  The sign-in ID is given at build time, never committed
  (`mobile/README.md`); a build without one says sign-in is not set up
  yet, as the iPhone app does until its sign-in lands. Signing out
  always forgets the account on the phone.
- **`Document.copy_gates`, `compensation` and `set_compensation`.**
  `copy_gates` gives other samples one sample's whole gate tree (each with
  ids of its own, a boolean's operands and a quadrant set followed),
  replacing their gates or added after them, and names the channels a
  target lacks. `compensation` shows the spillover matrix a sample carries
  and the file's own; `set_compensation` turns it off (the identity, as the
  editor's Reset does) or back on (the file's $SPILL), keeping every event
  and gate. All can be named through `document_rpc`.
- **`Document.add_quadrant`.** Adds a quadrant as the editor's quadrant
  tool does: four rectangle gates crossing at one point, with open outer
  sides and a shared quadrant-set id, named Q++, Q+-, Q-+ and Q--. It can
  be named through `document_rpc`.
- **`openflo.document_rpc`: a `Document` driven by named calls.** A front
  end that cannot hold the Python object (a JavaScript UI talking to a
  WebAssembly worker, a script) sends `{'id', 'method', 'args'}` and gets
  `{'id', 'ok', 'result'}` or an error reply; only the listed `Document`
  calls can be named, and every failure is a reply, never a raise. Answers
  are plain data, numpy arrays packed as little-endian bytes with their
  dtype and shape. `fcs_event_count` reads a file's event count from its
  HEADER and TEXT without touching DATA (`$TOT`, else the DATA size over
  the bits per event), and `open_fcs` refuses a file above an optional
  event cap before any event loads.
- **A headless gating document: `openflo.document.Document`.** Opens FCS
  files, OpenFlo sessions and FlowJo workspaces through the same openers
  the gate editor uses, lists samples, channels and the gate tree, adds,
  updates and deletes gates (the editor's rules: one threshold per channel
  and parent, a deleted gate takes the gates under it), and reports per
  gate the event count, %Parent, %Total and the Median, Mean, GeoMean and
  CV of each channel from the editor's own statistics code. It also bins a
  2-D density for a plot on any display scale (the only float32 data it
  returns), and `save_session(path)` writes a new session the editor opens
  with the same gates and numbers (checked both ways in the real editor:
  every count and statistic of five gate kinds on two samples identical).
  It never writes a file it read (a session, a workspace, an FCS file, a
  processed-data sidecar or its transform record, including a sidecar
  sample's raw FCS): no lock, no save in place, and a save onto one of them,
  or whose sidecar copy would land on one, by any spelling, symbolic link or
  hard link, is refused before anything is written. Every file is written
  to a new temporary file (never one already there) and moved into place
  only when all are written, so a failed or interrupted write leaves nothing
  behind. A save over an earlier save first removes the transform record
  beside each sidecar copy, as the editor's saver does, so a sidecar copied
  without a record is never paired with the earlier one (which gave a wrong
  median). It also removes, for each sample saved without a sidecar (opened
  from its raw FCS, or not found), the files the opener would find for it by
  name in `<stem>_data`, so it never reopens from an earlier save's sidecar.
  A sidecar or record that changed on disk after it was opened is
  refused rather than copied under this document's gates. A gate
  that would rest on itself through a boolean's operands is refused, and a
  density of a population that cannot be computed says why. Answers are plain dicts, lists and numpy
  arrays, for the phone app's JavaScript bridge; it runs without FlowUtils.
  The editor's loader and session code now call the helpers this shares
  (`sample_prep.sidecar_sample`, `read_sidecar_checked`,
  `restore_sample_transforms`, `stored_transforms`, `sample_name_for`,
  `mark_processed_transforms`; `session_format.column_records`,
  `qc_records`, `json_safe`), moved out of the editor unchanged.

### Changed
- **LICENSE.txt is now the plain MIT text.** The citation request moved
  out of it (it stays in the README and CITATION.cff), so GitHub and license
  scanners recognize the license as MIT. The license terms are unchanged.
- **US spelling in all app text.** Tooltips, messages, CLI help, the user
  guide and the phone app now use US spelling (color, center, canceled,
  neighbor, analyze...). `scripts/us_spelling.py` holds the one table of
  words spelled differently in British English: the test suite fails on a
  British form in user-visible text, and `--list` prints every place a US
  table word appears, for a later British/European edition. Two tooltips
  no longer say "Prism-ready"; they describe the column-table export.
- **New app icon.** Two cell populations on a dot plot, the hot one inside
  a white gate with a soft glow, on a deep indigo tile. It is the desktop
  window and Windows installer icon, the iOS app icon, the Android launcher
  icon (adaptive, with a monochrome layer for Android 13+ themed icons) and
  the splash screens, all drawn by `openflo.app_icon`.
- **Phone app: Android 16 (API 36).** The Android app now targets API 36,
  which Google Play asks of new apps and updates, on Capacitor 8. Android
  16 always draws the app under the status and navigation bars: the page
  keeps its controls clear of them as before, and the bars' icons now follow
  the app's theme (dark icons on the light theme). Android 7.0 (API 24) is
  now the oldest Android the app runs on (was 6.0), as for Capacitor 8.
- **Phone app store builds.** Two Codemagic workflows, started by hand,
  build the signed Play app bundle (`android-release`) and the signed App
  Store archive (`ios-release`); neither uploads anything. The app's version
  now has one source, `mobile/package.json` (1.0.0), and the build number
  comes from the workflow. A release guard (`mobile/scripts/release_check.py`,
  which the Android Gradle build also runs before any release task) refuses
  a store build with Google's test or malformed AdMob IDs, an empty or
  malformed Play licence key, no upload key or no build number, and checks
  the built file for test ad IDs and debug settings. The iPhone app answers
  the export-compliance question in Info.plist. The phone Settings page
  shows the Privacy Policy and Terms links to every user, not only by the
  purchase buttons.
  `mobile/scripts/check.py` runs the Kotlin unit tests where an Android SDK
  is set up (cloud sessions install one). Setup steps: `mobile/RELEASE.md`.
- **The phone app has no sign-in.** The Google and Apple sign-in buttons,
  their native code and libraries, the Android return link for Apple's page
  and the iPhone sign-in build settings are gone, for both phones. The
  ad-free unlock is bought and restored through the phone's store account
  alone, and a purchase no longer carries a hash of the signed-in email.
  The iPhone privacy manifest drops the UserDefaults entry only sign-in
  used. `mobile/tests/test_no_sign_in.py` keeps sign-in from coming back.
  The cloud Mac build now compiles and runs the iOS ad-free rules too.
- **Professional wording in app text.** The phone tutorial, the welcome
  line, the one-time plan's note (now "One-time purchase"), the report
  rate-limit message (now true for both the per-network and the overall
  limit) and the desktop auto-gate help use a plain, professional register;
  the tutorial sample is described as synthetic.
- **OpenFlo is published by Pocket Lab Essentials LLC.** OpenFlo stays the
  product name. Help > About OpenFlo, the phone app's Settings, the Windows
  installer's publisher and copyright fields and LICENSE.txt name the
  company as publisher and copyright holder. The MIT licence itself is
  unchanged.
- **A workspace that names one file twice keeps the first sample.** When
  a FlowJo workspace lists two samples of the same single-data-set FCS
  file, OpenFlo now imports the first and says in the loading notes that
  the second was not imported. Before, both loaded as one sample and the
  second's gates replaced the first's without a word.
- **Phone app: a neutral dark background, the desktop's.** The dark theme's
  background and text are now the desktop's dark window colours (#0f1013,
  #e7e8ec) instead of a blue-tinted set; its other greys are near-neutral at
  the same or higher contrast. The Android window, system bars, splash
  screen and the browser's bar colour follow.
- **Phone app: room for the tools on a foldable on its side.** On a nearly
  square screen held sideways (a foldable opened, a tablet), the samples
  column and the sheet under it keep at least 300 px (was 160), so the
  handle labels show whole and the gating tools fit in two rows. With
  larger text the column grows with it (390 px at 130%, still whole labels
  and two rows) up to half the screen's width; at 200% it stops there and
  the tools take three rows. Phones on their side keep their full-height
  plot, at 130% text too.
- **Behaviour change: exported FCS files now carry the session's channel
  names.** File > Export > Populations (FCS), Populations, all samples
  (FCS), a population's own FCS export, Debarcode's Save each as FCS and
  Normalize batches' written copies used to write each file's own $PnS,
  so a relabel (Label channels from vial labels, a template) never reached
  them. By default each channel now carries the label set explicitly in
  the session, in every exported file: a relabel (Label channels from
  vial labels, also one that names a channel as the view already shows
  it) or a template's label, kept through Undo, Redo and a save and
  reopen. Every other channel carries the file's own name, so a file from
  a different panel keeps its names, also after the first-loaded file is
  removed; "Revert to the file's labels" makes those channels the file's
  own again. Preferences > Export, "FCS export channel names: Each file's
  original names", writes every file's own names as before. The
  command-line tools write no FCS files and are unchanged.
- **Phone app: the Ellipse tool draws FlowJo's ellipse on log and logicle
  axes.** The gate is the ellipse that fits in the dragged box as the plot
  shows it, as in FlowJo, instead of the ellipse in the data's values,
  which looked lopsided on a log or logicle axis. On two linear axes
  nothing changes: it is still stored as an ellipse. On a log, logicle or
  arcsinh axis it is stored as a 64-point polygon on that ellipse with the
  ellipse's area, the same way a FlowJo ellipse on such axes is read from a
  workspace. The polygon is marked as drawn as an ellipse, so the phone
  resizes it by its box's four corners (it stays an ellipse on the plot)
  instead of offering 64 point handles. The desktop shows it, and exports
  write it, as a polygon. While dragging, the preview is that ellipse.
- **Moving a whole gate works in display space, as FlowJo and the phone
  do.** Dragging a rectangle, polygon or ellipse by its body, or moving a
  gate with the arrow keys, now moves it by the same distance on the screen
  on a log, logicle or arcsinh axis, so it keeps its look there and its
  stored size changes (a box from 10 to 100 moved up a decade on a log axis
  is 100 to 1000; before, the same stored amount was added to each side,
  which stretched it on screen near zero). An ellipse keeps its tilt. An
  arrow key's step is a share of the axis as shown. On a linear axis
  nothing changes. Open sides stay open, and a side below a log view's
  floor stays where it is (an ellipse reaching there moves its centre and
  scales as its half on the axis does).
  The desktop and the phone are tested against one table of answers.
- **Phone app: the plot is always square, with the samples beside it.**
  The plot is now a square (its data area too), as large as the screen
  allows. The samples and gates sit in the room it leaves, always shown:
  below the plot with the phone upright, to its left on its side. The
  "Samples & gates" handle is gone; the bottom sheet still pulls up for
  the gate tools and plot options, and the stats still pull in from the
  right. On its side the sheet sits under the samples list, so drawing a
  gate no longer shrinks the plot.
- **Phone app: a traced polygon keeps only the loop it closes.** When the
  finger comes back across its own path (overshooting where it started,
  or with a lead-in before the outline), the gate is the loop the finger
  closed, from the point where it crossed; the lead-in and the overshoot
  are left out. A small wobble where the finger landed does not count as
  the loop.
- **The gate editor's handled errors read the same way in the log pane.**
  The 61 problems the editor catches and carries on from (a session part
  not restored, a contour skipped, a drag-and-drop that could not register,
  a report section left out) used to print as tagged lines such as
  `[session] tabs not restored: ...`. They now go through the shared error
  note: one `[handled] session: tabs not restored: RuntimeError: ...` line
  on the log pane, and an entry in the list the diagnostics read. The raw
  drop-event echo on every file drop is now a debug log line and no longer
  shows in the pane.

### Fixed
- **Copy cannot close OpenFlo on Windows with Python 3.14.** Tk 9.0.4,
  which comes with Python 3.14 on Windows, closes the whole program when
  text is copied from a window that has not been drawn yet. Every Copy in
  OpenFlo (tables, methods text, error details, samples, file paths, the
  citation and the diagnostics report) now makes its window first, so the
  copy works.
- **Python 3.14 on Windows: Preferences and every dialog with a list open
  again.** python.org's Python 3.14 for Windows ships Tk 9, which reports a
  list's size as it was given ('10c') instead of in pixels; reading it as a
  whole number stopped Preferences, FMO gating and the other dialogs with a
  scrolling list from opening. Sizes are now converted to pixels in any
  unit, so Tk 8.6 (Python 3.11 to 3.13) and Tk 9 both work.
- **Layout editor: an item that cannot be drawn says so, even right after
  a resize.** A redraw from an edit did not cancel the one a resize had
  scheduled a moment before, so that one started the page over while it
  drew: changed items were drawn twice, and the "Could not draw an item"
  message could be lost. An edit's redraw now replaces the waiting one.
- **The getting-started tour no longer covers what it points at after the
  window moves.** The tour card is placed beside the part of the editor
  each step is about; when the editor moved afterwards (dragged, or
  settled by the window manager after opening, as on macOS) the card
  stayed where it was and could cover that part. It now moves with the
  editor, including on macOS, which does not always report a move.
- **Windows: a BD Accuri well opened by two loaders at once no longer
  fails.** Copying one well into OpenFlo's cache from two threads at the
  same moment stopped one of them with "Access is denied", because Windows
  will not replace a file another thread has open or is replacing. A
  whole copy already in place is now kept.
- **Windows: Stop receiving and a second connection end a Nearby send in
  progress.** Windows does not wake a blocked read when the connection is
  shut down from another thread, so the transfer or pairing being served
  hung on until its own timeout. The connection is now closed as well.
- **Windows: long lists in dialogs that fit the screen no longer scroll.**
  Lists such as Clustering markers stopped at a fixed share of the screen
  height, so with Windows' taller rows 28 markers scrolled on a 768-pixel
  screen even though the whole dialog fitted. A list now takes all the room
  the screen gives, less what the dialog's other controls measure.
- **Windows: a project archive with a backslash or NUL in a file name is
  refused there too.** Python's zip reader turns a backslash into a folder
  separator on Windows and cuts a name at a NUL, so such a name passed the
  check that refuses it on macOS and Linux. The name as stored in the
  archive is checked now.
- **A run record lists a file once however its rows spell its path.** Two
  rows naming one file differently (a "." in the path; on Windows other
  letter case, or "/" for "\\") made two entries in the run record, one of
  them marked as not run.
- **Windows: the error report in Send feedback shows plain line ends.**
  The report is written with Windows line ends there; the form now reads
  them as ordinary line breaks.
- **macOS: Escape closes the Getting started tour.** The tour put the
  keyboard on none of its buttons, so on macOS keys stayed with the main
  window. Next now has the keyboard when the tour opens, as the welcome's
  first button does.
- **Installing with the oldest supported packages no longer needs a C
  compiler.** The zeroconf floor is now 0.132.2, the first release with
  Windows and Linux wheels.
- **Dropped and double-clicked sessions open.** A `.flowsession` or
  `.flowproject` file dropped on the editor was ignored: a drop only looked
  for FCS files and workspaces. It now opens as File > Open session does,
  offering to save the current session first; dropped with other files, the
  first session opens on its own and the status line says what was left out
  (or, when it does not open, why). A session found inside a dropped folder
  is still not opened, so a folder drop loads its samples as before. OpenFlo
  also opens a file named on its command line, and the Windows installer
  (and `setup.bat`, or `setup.bat filetypes` on its own) registers both file
  types for the current user, so double-clicking one opens it. A project
  archive (from a drop, File > Open session or Nearby send) now unpacks in
  the background with the busy bar showing (the offer to save the current
  session comes once it has unpacked, and a second project waits for the
  first), and a dropped session opens once the drop has returned: a large
  project dropped from a slow USB stick unpacked on the window's own thread,
  inside the drop, and Windows reported OpenFlo as not responding.
- **A batch run whose gates leave too few events no longer stops with a
  raw error.** When gating left almost nothing (a gate on a channel the
  samples do not have keeps no events), `openflo-run` stopped with
  sklearn's or umap-learn's own error. There were two places. A sample with
  k or fewer events failed phenograph clustering, the default; it is now
  left unclustered (every event unassigned, -1) with a message, and its
  stats file still reads. A group with
  fewer than 4 events crashed at its UMAP; its UMAP and pair scatters are
  now skipped with a message. A comparison where one group has no events
  is no longer written with only the other group's rows. The run says
  which group had none, removes an earlier run's file for that pair, and
  exits non-zero. A sample with no events is named, with a note that it is
  left out of its group's means and sample count (n).
- **A batch run no longer keeps every event at a gate on a missing
  channel.** In `openflo-run` and batch runs, a threshold, interval,
  rectangle or polygon gate on a channel the sample does not have (FL1-A
  named FL1-H, say) was skipped, so the whole sample passed it. The app
  already read that population as NA. The batch run now keeps no events
  there, as the app does, and logs a warning naming the gate and the
  channel.
- **A gate OpenFlo cannot read no longer shows its parent's numbers.** A
  gate of a kind this version does not know (from a newer OpenFlo, say) or
  with no kind selected every event, so its population reported the
  parent's count, 100 % of parent and the parent's medians under its own
  name. It now selects nothing, and its population and every one under it
  read NA in Statistics on the desktop and the phone; the desktop gives the
  reason ("gate kind 'x' is not known to this version of OpenFlo"), and
  the phone draws no outline for it. So does a gate
  missing a field its kind needs (a rectangle without a corner, a polygon
  of two points), which used to stop the statistics of its whole sample or
  admit every event; such a gate is kept, so a save writes it back, but
  not drawn. A polygon or ellipse whose shape could not be read used to
  admit every event too.
- **A damaged session file says what is damaged.** Opening one (File, Open
  session; resuming an autosave; Upgrade saved session; the phone) could
  end in a raw Python error, in about a third of 1,500 randomly damaged
  copies of the sample session. The session's structure is now checked at
  open (the sample list, each sample's names and paths, each gate's id,
  parent, name and boolean operands, the session's own records and
  lists), and a damaged file is refused before anything closes, with a
  message naming the sample or gate. Fields read leniently before (a
  sample's transforms or compensation, its saved-with version) still are.
- **BD Accuri C6 values above the channel's range stay at the top of the
  scale.** The C6 records some area values (FSC-A, SSC-A and others) above
  the 16.7 million its files give as the range: in the public C6 files we
  checked, up to 6 % of a well's FSC-A events. The FCS standard says to
  mask such values to the range's bits, so they wrapped round to small
  values and looked like debris. For Accuri files (a `.c6` well, or an FCS
  file whose `$CYT` names Accuri) they are now set to the top of the scale,
  and the loading notes say how many were in each channel. flowCore's
  `read.FCS` also caps values at `$PnR` (`truncate_max_range`), but only
  after the same mask, so it wraps these values as FlowIO and FlowCal do;
  FlowJo's Accuri page gives the 16.7M range but not how it reads values
  past it. Files from other instruments keep the standard's mask.
- **More FCS files that other programs open now open in OpenFlo.** Five
  header faults that some instruments and exporters write made OpenFlo
  refuse the file as "damaged or not an FCS file". Each is now repaired
  while reading, following the FCS standard, and the sample's note says
  what was repaired:
  - the HEADER leaves the data position blank (read where TEXT says);
  - TEXT has no $BEGINDATA / $ENDDATA (read where the HEADER says);
  - the ANALYSIS section is marked empty in a non-standard way, such as
    0 and -1 (read as empty);
  - $PnB gives a bit count such as 10 for values stored in 16-bit words
    (read as 16-bit words, keeping only the bits $PnR allows, when the
    file's $TOT confirms that layout; otherwise the file is refused with
    a message naming the $PnB, instead of an unexplained error);
  - $TOT is missing (the events are counted from the data size).

  A file whose TEXT section ends without its closing delimiter used to
  open with the last keyword's last character silently dropped (a
  channel name "FL3-A" read as "FL3-"). OpenFlo now reads up to the
  delimiter when the HEADER simply ends TEXT a few bytes early, and
  otherwise keeps the value as written; either way a note says so.

  The file on disk is not changed, and any other file that opened before
  opens exactly as before. This covers the editor, the phone app, the FCS
  inspector, compensation, workspace export and run templates.
- **Batch normalisation's robust spread uses FlowJo's cut points.** It took
  half the 15.865 to 84.135 percentile range, while the statistics table's
  FlowJo rSD used 15.87 to 84.13; both now share one constant, so the two
  give the same number (the spread moves by about 1 part in 10,000).
  Preferences' default statistic forms and the symlog view's starting
  cofactor now read the library's defaults instead of their own copies.
- **An rCV, rSD or GeoMean column now says which formula made it when it
  is not the default.** With Preferences > Statistics set to FlowJo's
  percentile rCV, the heading reads, for example, "rCV FL1-A (linear,
  FlowJo percentile form)"; the textbook GeoMean says "textbook form". A
  table mixing forms says "form differs by sample". Default columns are
  unchanged. Before, a desktop set to FlowJo's form and the phone (always
  the default) wrote different numbers under the same "rCV" heading.
- **Behaviour change: polygon gates no longer shift when moved to another
  scale.** Exporting a FlowJo workspace, reading one back, reopening a
  session whose channel scale changed, and command-line gates and templates
  all put a polygon onto another scale. Each edge was cut into a fixed 16
  straight pieces, and on a logicle axis the edges bend, so the gate moved a
  little: on generated data 79 of 39,495 gated events (0.20%) changed sides
  in an export and re-import, and the exported polygon, read with straight
  edges on the linear axes the workspace declares (FlowJo's rule), put 41
  of 23,576 events on the other side (not checked in FlowJo itself). Edges
  are now cut only where needed, so no traced piece strays more than 3
  millionths of the gate's size from the drawn edge, measured on the scale it
  was drawn on: both counts are 0 on that data, though an event within a few
  millionths of an edge can still fall either side (about 1 in 100,000 on
  random gates). A workspace OpenFlo wrote reads back with the polygon's own
  corners, GPU acceleration on or off, and repeated round trips no longer
  multiply the corner count. An exported polygon now has from several
  hundred to a few thousand points, where it had 16 per edge. The gate list
  export still shows each polygon's drawn corners in linear units.
- **OpenFlo opens when it is started without a console window.** Started
  from the `openflo-gui` program a pip install adds on Windows, or with
  `pythonw -m openflo.gui`, OpenFlo stopped before its window appeared and
  showed no error. It now opens, and a crash report from Python goes to
  the `openflo-gui.log` file in your temporary folder.
- **PowerPoint decks with an odd character in a name.** A sample or page
  name holding a control character (an FCS keyword can carry one) made the
  layout editor's PowerPoint export write a slide PowerPoint could not read,
  so the whole deck failed to open. Those characters are now left out of
  the slide's name, as are bytes in a file name that are not UTF-8 (they
  stopped the export part-way). A failed export no longer leaves a broken
  file behind. The decks the export tests write (a page, a batch and the
  name and size cases) were checked with Microsoft's Open XML validator
  and have no errors.
- **Renamed quadrant gates on the phone keep their labels apart.** A
  quadrant gate's name was placed by reading its corner from the default
  "Q+-" name, so after renaming all four stacked in one corner. The engine
  now reports each gate's side of the crossing, and the label follows it,
  whatever the gate is called and whichever way round the axes are.
- **The error report's tokens now cover folder and file names with spaces,
  relative paths, and the names of data, figure and report files (.fcs,
  .wsp, .csv, .png, .pdf, …) of samples that were not open.** Before, a
  path stopped at its first space, so the rest of the folder and file
  names stayed in the report.
- **Report a problem no longer stalls on an error report with a very long
  line.** A line over 2000 characters is left out, and only its length is
  kept (a 64 KB line took about 20 s); none of it is sent.
- **Run history keeps a day's good results through a failed or partial
  re-run.** A run in which no unit wrote its population table is now
  marked failed and replaces nothing (it used to count as finished and
  hide that day's earlier run). Rows are superseded per experiment date
  and group: re-running one group of a day replaces only that group (and
  a sample moved to another group is not counted twice), and the
  across-run comparison takes one value per group and day.
- **Run history works with every CSV style.** Population tables and
  `history.csv` were written in the CSV style chosen in Preferences but
  read back as plain CSV, so with the semicolon or a comma-decimal system
  style the history came up empty with no error. These files are now
  always written in the standard style (comma, decimal point) and read
  with sample, group, trial and population names as text (`007` stays
  `007`); tables already written in a semicolon style are still read.
  Exports from the Run history window keep the chosen style.
- **Run history files are crash-safe.** Run records, FlowSOM reference
  maps, run templates (saving one and freezing a reference into it) and
  the run tables are written whole or not at all, and one unreadable
  table is left out of the history and named on the run's final line
  instead of stopping every later rebuild. A template whose compensation
  matrix was held as an array now saves.
- **A boolean gate that lost an operand is named as the gate list names
  it.** The status line after applying a template, deleting a gate, or
  restoring a session named an imported boolean gate by its kind and
  operands ('B  AND(0)') instead of its population name ('both'); it now
  uses the name the gate list shows, on the desktop and the phone.
- **Highlight gated on a histogram follows the Y axis.** Each gate's curve
  was always drawn as a fraction of the gate's events, so with the Y axis on
  Count or % of Max it lay flat along the bottom. It now uses the Y axis the
  histogram uses, as FlowJo draws a gated population over its parent: Count
  is the gate's events per bin, % of Max puts the gate's own tallest bin at
  100, Fraction is unchanged. The curve is binned on the histogram's own bins
  (on a Symlog axis it was a little off them) and from the histogram's own
  events: Max points, which caps only the scatter modes, and a population's
  full-density mark no longer change it.
- **Phone app: a population whose count is not known no longer breaks
  the statistics.** A population resting on a gate of unknown region (a
  FlowJo ellipse the import could not convert, a boolean gate that lost
  a gate it combines) stopped the stats table and quick stats from
  drawing; its count now reads NA, as on the desktop.
- **Middle-button pan on a Log axis.** Dragging the plot with the middle
  button moved a Log axis by an even step in data units: the view grew
  wider at one end and narrower at the other, and a drag to the right took
  its left edge to zero, which a Log axis cannot show. The pan now moves
  each axis in its own scale (decades on Log, the drawn view on Logicle,
  Arcsinh and Symlog); a Linear axis pans as before.
- **Phone app: a gate side below a log axis's floor stays put when the gate
  moves.** On a log axis a value at or below zero (or under 1e-6) is drawn
  at the axis's floor. Moving the whole gate (or placing a copy of it) used
  to lift that side off the floor to a tiny positive value; it now keeps
  its stored value exactly while the rest of the gate moves, as on the
  desktop. An ellipse whose box reaches under the floor moves its centre
  and scales by the half of its box still on the axis; one whose centre is
  under the floor stays as it is on that axis. Pulling such a side by its
  handle still moves it; pulling another corner of an ellipse fills the new
  box with the side under the floor kept where it is. A quadrant's crossing
  below the floor still goes with the finger, as the desktop's crossing
  drag puts it where the pointer is. The table of moves the phone and desktop share
  (mobile/tests/gate_moves.json) now holds these cases too.
- **FlowJo .wsp and Gating-ML templates follow the marker.** Applied to a
  sample whose panel puts a marker on another detector, a .wsp template's
  gates now read that marker (taken from the workspace sample's $PnS), as a
  saved OpenFlo template's already did; they stayed on the source's
  detectors and gated another marker. A Gating-ML dimension named by a
  marker reads the detector carrying it instead of being reported missing.
  A population whose name matches a marker no longer moves to that marker's
  detector. A saved template now keeps a 1-D gate's own name (its marker
  goes in a separate field, `channel_label`; OpenFlo 3.0.0 does not read
  it, so 1-D gates in a template saved now do not retarget there). The
  FlowJo axis a .wsp gives for statistics moves with the gate. In the
  library, `relabel_gate_for_sample` also moves a channel named by a marker
  the sample labels (not one of its detectors) to that marker's detector,
  and takes `legacy_label=False` for gates whose `label` is a name.
- **Histograms on a Log x axis show the data's decades.** A scatter (or
  other linear) channel shown on Log drew its histogram as a sliver at the
  right edge of an axis about a thousand decades wide whenever the data
  reached near zero. The axis now starts where the bins do: just below the
  data when every event is positive, else six decades below the top (events
  at or below zero are still counted in the note on the plot).
- **The active sample stays in the tab you are looking at.** Switching to
  a tab that does not hold the active sample, or taking the active sample
  off a tab, left it outside the tab: new gates went to a sample the tab
  hides, and "Apply template to…" with nothing selected ticked nothing.
  The active sample now moves to the sample of the tab's selected row, else
  the tab's first sample. An empty tab leaves it as it is.
- **Pipeline Workspace runs use a row's or group's FMO set.** FMO files set
  on a row or group were shown ("N FMO") but never read. A run now pairs
  each FMO file with its channel by name, reads it as the member's events
  are read (the same QC, the member's compensation, transformed), takes the
  cutoff at the 99th percentile of its values inside the member's gated
  population, and marks each event positive or negative on that channel.
  The cluster table gains a percent-positive column per FMO channel and a
  phenotype, and `<label>_fmo_thresholds.csv` lists every cutoff. FMOs only
  annotate: the events clustered and the clustering are unchanged. A file
  naming no channel is skipped and named on the run's final line; a file
  shared by several samples with one compensation is read once, before the
  queue starts.
- **Pipeline Workspace runs use a row's or group's comp beads.** Bead
  files set on a row or group were shown ("beads:N") but never read. A run
  now pairs each bead file with its channel by name, as the compensation
  editor's Auto-fill does, builds the matrix from them and applies it like
  a row or group matrix. Each bead set gives its own matrix, so samples
  from different acquisition runs keep their own beads; samples sharing a
  set build it once. The files are read before the queue starts, without
  freezing the window. Beads that cannot give a matrix (a missing file, a
  file that fits two channels equally, none naming a channel) stop that
  unit with the reason; a channel with no bead file is left uncorrected and
  named on the run's final line.
- **Pipeline Workspace runs apply a row's or group's compensation
  matrix.** It was shown in the tree, but the run used the editor's
  sample as it was, or a reload with the matrix saved when the row was
  added. The run now puts the row's matrix, else its group's, on its own
  copy of the sample (events, transforms and computed columns kept, as the
  compensation editor's Apply does), or on the reloaded file; the editor's
  sample is untouched. A matrix that cannot be applied stops that unit with
  the reason instead of running on another compensation. The run folder's
  `<label>_members.txt` has one line per sample: live or reloaded, which
  compensation, and its gate's event count. A gate keeps a different number
  of events under another matrix: for a sample open in the editor the line
  gives both counts, and a change of more than 5% is named on the run's
  final line, as is a unit whose members are compensated differently. Each
  member's compensation is taken when Run is pressed.
- **Pipeline Workspace: the Comp column says which compensation a run
  uses, and a run with none is refused before it starts.** The order is the
  row's own beads or matrix, else its group's, else the sample's matrix in
  the editor now (an adjustment made after adding it counts, shown as
  "(editor, changed)"), else the matrix saved when it was added. A row with
  no compensation whose sample is not loaded in the editor would have been
  reloaded and clustered uncompensated; Run now refuses it and names it. A
  loaded sample with no compensation still runs as the editor shows it, and
  the run's final line names it. (Runs applying the row and group beads and
  matrices follow in the next changes.)
- **The GeoMean and rCV preference tips say the choice is global.** They
  said it "applies to statistics computed from now on", but the forms are
  one global setting, not saved with a session: changing one changes the
  numbers already on screen, in layout stats boxes and exports on their
  next redraw, and in a session opened later. The tips now say so.
- **"Apply template to…" ticks the selected samples, not every sample.**
  The dialog opened with every listed sample ticked and Overwrite chosen,
  so pressing Apply as it stood replaced the gates of every sample in the
  tab. Now the samples selected in the sample list are ticked (a trial row
  stands for the members it shows), else the active sample, and the dialog
  says so under its heading. "Select all" still ticks every sample.
- **Re-placing a threshold with "Apply to all shown" moves it on every
  sample.** A second double-click in histogram mode moved the active
  sample's threshold but added one more on every other shown sample each
  time. The copy on each other sample now replaces that sample's threshold
  or interval on the same channel under the same population, keeping its
  own name and colour, as on the active sample. A copy rooted only because
  a sample lacks the parent population leaves that sample's own root gates
  alone.
- **Adding a derived channel under a name already in use asks first.**
  "Add to all samples" with an existing name and a new formula replaced the
  channel in every sample with no word, and gates drawn on it then gated
  the new values. It now asks (default No), naming the samples and the
  formula it replaces, and refuses while a gate is drawn on the channel in
  a sample it would change, in any tab. The same formula again (to reach
  samples loaded since) asks nothing. Remove's "gates on it" check now
  looks in every tab's own gates too.
- **"Add MESF column" writes the bead calibration only where it holds, by
  default.** It went into every loaded sample with the channel, whatever
  the instrument, date, detector voltages or tab, and replaced a MESF
  column a sample had from its own beads. The calibration window now has
  **Apply to: this batch** (default: the samples acquired like the bead
  sample, read from the FCS keywords as compensation does, in the active
  tab), **every sample in this tab**, or **bead sample only**; hover the
  batch line for why each other sample is left out. It asks (default No)
  before replacing an existing MESF column, and No applies nothing. Samples
  without acquisition keywords (CSV files, some converters) are never in a
  batch: pick "every sample in this tab" for them.
- **Library: `WspWriter` no longer edits the gates it is given.**
  `add_sample` kept the caller's gate dicts and `write` added an `id` to
  each, so `WspReader.extract_gates()` output came back changed, and an
  edit made between `add_sample()` and `write()` reached the file. The
  writer now copies each gate. The GUI's FlowJo export was not affected.
- **Load template changes channel labels only when you press Apply, and
  Undo puts them back.** A template's channel labels used to go into the
  session before the "Apply template to…" dialog, so Cancel (or Apply with
  no sample ticked) still relabelled every sample, Undo said "Nothing to
  undo", and the X / Y pickers jumped back to FSC / SSC. Now the labels
  change on Apply, as part of the template's one undo step (with the gates
  of every ticked sample); the chosen X / Y channels stay; the dialog names
  the labels Apply will change, which apply to the whole session, not only
  the ticked samples; and the status line says which channels were
  relabelled. The labels join the session's own, so a sample loaded later
  keeps them.
- **The compensation window keeps "Apply to: this sample", applies only to
  samples the tab shows, and says which sample it is for.** Load…, Reset to
  identity or an Optimize result used to flip "this sample" back to "this
  batch", so Apply recompensated every sample of the batch, with no undo.
  The window now keeps the scope the user chose; "this batch" is only the
  default until then, and Apply reads the batch again, never widening "this
  sample". In a tab, the batch holds only the samples the tab shows (plus
  the window's own sample); the others are listed on hover as "not shown in
  this tab". The window stays tied to the sample it was opened on, and now
  names it in its title and in "this sample (...)". If that sample is
  removed or reloaded, Apply refuses with a message instead of failing or
  reaching another sample of the same name; Open session closes the window,
  and opening Compensation on another sample replaces it.
- **Open session opens the session alone instead of mixing it into the
  one already open.** File > Open session (and Open recent, a project
  archive, the backup offered for a damaged file) used to apply the
  opened session on top of the window's: its samples, gates, trials, tabs,
  layout, channel scales, ranges and labels, and samples kept offline all
  stayed, Save switched to the opened file and the window looked saved, so
  the next Ctrl+S or Save and close wrote the old session's samples and
  gates into the other session's file. Now OpenFlo first asks whether to
  save the current session (Save, the default / Don't save / Cancel); it
  does not ask when every change is saved in the session's own file. The
  current session is closed only once the other file has been read, so a
  file that will not open leaves it as it was. Samples of the old session
  still loading are dropped, a watched folder stops, and its tool windows
  close. Opening is refused while a sample move to or from another window
  is under way.
- **A fix applied to some results is applied to those results only.** In
  the fix review window, ticking some rows and pressing Apply marked the
  fix as applied to the whole session: the unticked results were never
  offered again, Review fixes listed them as applied though unchanged, and
  every later export said the correction was in, including exports of
  uncorrected samples. One decline also hid the fix from results added
  later. Now each unticked row is declined for its own result; the fix is
  still offered for every other result, including ones added later.
  Whether a result was corrected is read from the result itself (its kept
  original), and each export's "corrections" stamp names only the fixes
  applied to the samples it was made from (plot image, Gating-ML, FlowJo
  workspace, population FCS files, debarcoded FCS files, layout pages,
  slides and PDFs, and the report). A session saved before this keeps its
  declines: they are turned into per-result declines once all its samples
  have loaded. A result that an older session listed as "applied" but that
  was never corrected is offered again.
- **Undo batch normalization no longer puts back values on an old scale.**
  After normalizing, a channel transform change, recompensation, a new
  column or a trim left the kept pre-normalization values on the old
  scale, and Undo put them back anyway: the sample's records described the
  new scale, so plots, gates and statistics were silently wrong, and later
  trims or columns were lost. Undo now restores a sample only while it
  still holds the normalized values; any other change to its data drops
  what was kept, and the status names the samples left as they are and
  says why. The Normalize batches window's Restore shows the same message.
- **Sessions keep their file links when moved between computers and between
  Windows, macOS and Linux (behaviour change only where links were broken).** A
  session saved on Windows and saved again on Linux or macOS (or the reverse)
  wrote a sample's relative link (`rel_path`) through the folder OpenFlo was
  started from, which also put that local folder into the file, and wrote the
  whole Windows path as the sample's file name (`basename`). A sample whose
  file was missing had its Windows path joined onto the session folder. And a
  sample whose raw file was not found when the session opened (kept offline, or
  loaded from its processed-data sidecar) had its good relative link replaced
  on the next save by one built from its saved absolute path, from the computer
  that last had the file. Now the link is always relative to the session file's
  folder (left out when the sample's path is not a path on this computer), the
  file name is split on both `\` and `/`, and such a sample keeps its saved
  path and the link it was opened with (carried over when the session is saved
  into another folder; when no link can be worked out there, as for a folder on
  another Windows drive, the old link is left out rather than written relative
  to the wrong folder). A path's own shape decides how it is read: a single
  letter and a colon at the start is a Windows drive, absolute only when a
  separator follows (`C:\x`), so a drive-relative `E:x.fcs` names the file
  `x.fcs` when the session is opened and a POSIX name with a colon (`a:b.fcs`)
  is not taken for an absolute path. A missing drive-relative sample is also
  saved again as `E:x.fcs` with the file name `x.fcs`, unless a file of that
  very name is in the session folder, so it is still found by name after a save
  on another system (before, Linux wrote `<session folder>/E:x.fcs` and Windows
  a path on that PC's current folder of drive E:). Opening reads links and file
  names written with either separator, in the same order as before (saved path,
  then link, then file name beside the session; case-sensitive where the file
  system is), so sessions written by the old saver, including those fields,
  still open, and a file named by an old whole-Windows-path file name is found
  beside the session or by *Locate missing*. Measured against the previous
  saver in the real editor: sessions whose samples were all found save the same
  apart from time stamps, also when saved from another working folder, saved
  into another folder, or copied to a new place. A project archive now also
  packs a sample found by its link or file name rather than only by its saved
  path, and finds it in the same order as opening does, a relative saved path
  read in the session's folder, as before.
- **Rows picked while files are still loading stay picked.** When a batch
  or session load finished, the sample tree re-highlighted the active
  sample over gates, samples or a trial picked in the meantime, and a file
  landing kept only the first of several picked rows, so "New tab from
  selection", Copy to tab and Apply to then acted on the active sample
  alone. Picks now survive the load; with nothing picked, or a pick that no
  longer matches the active sample, the active sample is highlighted as
  before. A reopened session highlights its saved sample once, as soon as
  that sample has loaded, and leaves later picks alone.
- **A new quadrant no longer drags another quadrant with it.** After
  reopening a session (or applying a template, pasting, copying or moving
  gates), a quadrant drawn on other axes could take the same internal link
  as one already in the sample, so dragging its centre also moved the other
  quadrant's dividers, off screen, and its four populations changed with no
  message. Each quadrant in a sample now keeps its own link, a session
  saved with two sharing one is separated on reopen, and a drag or typed
  divider moves only the quadrant on its own axes.
- **A template applied to several samples no longer links them.** Each
  target got its own gates but shared their inner lists, so unticking an
  auto-clean method (or changing its settings) on one sample did the same on
  every sample the template went to, and their counts changed with no
  message; a save and reopen then separated them. Each target now gets its
  own full copy.
- **Each tray tab keeps its own axis scales and ranges.** Setting a channel
  to linear (or a custom range) in one tab changed it in All and in the
  session's saved scales too. Each tab now stores its own scales and ranges
  when it is left and puts them back when shown; a new tab, or one from an
  older session, starts with the ones in use when it is first shown, a
  duplicate with its source's, and the session saves each tab's.
- **Undo and Redo say what they revert.** Undo returns to the tab its
  change was made in and can revert a gate on a sample the current tab does
  not show; the status line said only "Undo.". It now names the tab it went
  back to and up to two gates (removed, restored, switched on or off,
  changed) with their sample, marking samples the tab does not show, and
  counts the rest.
- **Undo past a sample load keeps that sample's gates.** Loads are not undo
  steps, so a checkpoint taken before a load did not hold the new sample:
  Undo dropped its gates and left the active sample's gates detached from
  the ones the session saves, so a gate drawn next could be lost. Samples
  loaded after the checkpoint now keep their gates and cluster labels.
- **Actions in a tray tab reach only what the tab shows.** A trial row in
  a tab lists only the trial's samples that tab holds, but several actions
  still reached the hidden ones. From a tab other than All:
  Delete gate on a trial row clears only the members the row lists, and on
  a sample row only the gates the tab shows (a gate that a hidden gate sits
  under or combines stays, and the status line says how many were kept for
  them); the trial and header
  check boxes, and a selected or dragged trial row (Copy to tab, Apply to
  other tabs, Set aside, a drop on another tab, the layout page or a Pipeline
  Workspace) take only the shown members; Delete all, Copy gates to, the
  template's sample list, typed coordinates for every sample, combination
  gates for every sample and Re-place on each sample reach only the tab's
  samples; and "Downsample to smallest" takes its display size from the
  tab's own samples. "Display + data", which cuts the data of every loaded
  sample in every tab, now asks first when it is turned on from a tab
  (default No), naming the sample that sets the size; its size no longer
  depends on which tab is active. The All tab behaves as before.
- **Sessions keep their file links when moved between computers and
  between Windows, macOS and Linux (behaviour change only where links were
  broken).** A session saved on Windows and saved again on Linux or macOS
  (or the reverse) wrote a sample's relative link (`rel_path`) through the
  folder OpenFlo was started from, which also put that local folder into
  the file, and wrote the whole Windows path as the sample's file name
  (`basename`). A sample whose file was missing had its Windows path joined
  onto the session folder. And a sample whose raw file was not found when
  the session opened (kept offline, or loaded from its processed-data
  sidecar) had its good relative link replaced on the next save by one
  built from its saved absolute path, from the computer that last had the
  file. Now the link is always relative to the session file's folder (left
  out when the sample's path is not a path on this computer), the file name
  is split on both `\` and `/`, and such a sample keeps its saved path and
  the link it was opened with (carried over when the session is saved into
  another folder; when no link can be worked out there, as for a folder on
  another Windows drive, the old link is left out rather than written
  relative to the wrong folder). A path's own shape decides how it is
  read: a single letter and a colon at the start is a Windows drive,
  absolute only when a separator follows (`C:\x`), so a drive-relative
  `E:x.fcs` names the file `x.fcs` when the session is opened and a POSIX
  name with a colon (`a:b.fcs`) is not taken for an absolute path (saving
  such a missing drive-relative sample on another system still writes it as
  before). Opening reads links and file names written with either
  separator, in the same order as before (saved path, then link, then file
  name beside the session; case-sensitive where the file system is), so
  sessions written by the old saver, including those fields, still open,
  and a file named by an old whole-Windows-path file name is found beside
  the session or by *Locate missing*. Measured against the previous saver
  in the real editor: sessions whose samples were all found save the same
  apart from time stamps, also when saved from another working folder,
  saved into another folder, or copied to a new place. A project archive
  now also packs a sample found by its link or file name rather than only
  by its saved path, and finds it in the same order as opening does, a
  relative saved path read in the session's folder, as before.
- **A sidecar pointer through a symbolic link out of the session folder is
  refused.** The check that a session's processed-data pointer stays inside
  its folder now follows symbolic links (on both the folder and the
  pointer), and refuses an absolute pointer written on any OS. When the
  `<stem>_data` folder is itself such a link, the sidecar is still read by
  its usual name there, and the log says so instead of that the pointer
  was ignored. A sidecar file in that folder that is itself a link out of
  it is not read by its usual name either (it was, after the pointer to it
  had been refused), and the log says why a pointer was refused: an
  absolute path, `..` steps out of the folder, or a symbolic link (it named
  a link even for `..` steps).
- **The generated spectral `controls.json` names its FCS files relative to
  its own folder** instead of by absolute path, so the generated folder can
  be moved or copied to another computer. `openflo-run --unmix-controls`
  reads a relative entry in a controls file against that file's folder
  (either separator); absolute entries (older files) still work; inline
  JSON is unchanged. The generated FCS files are unchanged. Behaviour
  note: a relative entry was read against the working folder before; it
  now is only when no file of that name is beside the controls file, so
  older controls files keep working, and where both exist the one beside
  the controls file is read (the rule is in `--help`).
- **Deleting a tray tab asks first and can be undone.** A tab that shows
  samples (or holds rows in its Presort zone) is confirmed, naming the
  samples it shows and how many of its own gates go with it; an empty tab
  still goes without a question. The deletion is an undo step: Undo puts
  the tab back where it was, active, with its gates, on/off states, order
  and view, and Redo deletes it again. Before, the tab's own gates went
  with no question and no way back.
- **Three menu actions no longer freeze the window.** The first Analyze >
  Compare embeddings… of a session ran the UMAP and scikit-learn import
  checks on the window's thread (3-17 s with nothing drawn); the dialog now
  opens at once with its method boxes "checking…" and fills them in from a
  background check, with the same defaults (UMAP and t-SNE ticked, missing
  methods greyed with the install hint). Kinetics Bins above 10,000 is now
  refused with a message (2,000,000 froze the window for about 7 s; at
  10,000 a typical run already has only a few events per bin). File >
  Export project archive… writes the zip in the background with the busy
  bar showing; a second export or closing the window meanwhile waits for
  it, and a failure is shown in the usual error dialog.
- **Remove trial from session, on a tab, no longer unloads the trial's
  samples the tab hides.** A trial row on a tab other than All lists only
  the trial's samples that tab holds, but removing the trial from the
  session unloaded every one of them, and the question gave only a count.
  Now the row's Remove trial from session unloads just the samples the
  tab shows; the hidden ones stay loaded, with their gates, in All and
  every other tab. The question names the samples it will unload and
  their gate count, says which hidden samples stay loaded, points to
  Remove trial from this tab and to the All tab for the whole trial, and
  Enter means No, as for a sample row. On the All tab the whole trial
  still goes, with every sample named.
- **Pipeline workspace controls do what they say** (control sweep, batch 5).
  A unit that fails keeps its reason on the run's final line ("Done: 0 ok,
  1 failed → … [✗] label: why"); before, the next poll replaced it. Cancel
  works, and a second Run is refused, while a unit's job file is still
  being written. Run leaves out items and groups unticked in the 👁 column
  (the status line says how many), and says so when every item is
  unticked. Right-click Copy sample (with gates), Move to another window
  and Alt-drag out now find the item's sample (they read a key items do
  not have, so they never worked). Load workspace… refuses a JSON file
  that is not a workspace and keeps the open one (it loaded as an empty
  workspace). Batch folder… can be cancelled: Cancel is enabled while it
  runs, stops the file being clustered and starts no further file. Import
  all skips samples already in the workspace (each copy was clustered
  again). Remove selected with nothing selected says so. The tree keeps
  its selection after Set comp / beads…, Set FMOs… and other changes.
  Group params Apply / Inherit and Markers Apply each take their own undo
  step. TriMap stays ticked by default. Installed but failing to load, it
  is unticked once the panel's background check answers; a run started
  before then warned about it to a user who never chose it. Now a run
  skips an engine that is on only by default (its box not clicked this
  session) with a progress note, not a warning. Ticked by the user, a
  TriMap that cannot load is still named on the run's final line and in
  the box's hover tip. A run folder that cannot be written (a read-only
  folder, or an `outputs` that is a file) is refused before any
  clustering, naming Preferences > Pipeline workspace; before, the error
  came after each unit had clustered. Undo of a Load workspace… puts back
  the folder runs write to as well as the workspace.
- **Pipeline runs write beside the saved workspace** (PIPELINE-16). Each
  run's `run_<date>_<time>` folder went under `outputs/workspace` in
  whatever folder OpenFlo was started from. It now goes in an `outputs`
  folder beside the saved (or loaded) workspace file; before the
  workspace is saved, beside the session file; with neither, where it
  went before. Preferences > Pipeline workspace > Run outputs chooses one
  folder for every run instead (Default goes back). The status line and
  Results… still show the folder, and Batch folder… opens its output
  picker there.
- **Number boxes say what is wrong instead of quietly using something
  else** (control sweep, input checks). Kinetics: Bins that is not a whole
  number of at least 2, or a Baseline ends at / Stimulus at that is not a
  number, is named in a message and Plot redraws nothing (they fell back to
  100 and the defaults); an empty Baseline or Stimulus still means its
  default. Absolute counts refuses a negative, inf or nan count, zero bead
  events, a zero concentration, volume or dilution, one volume without the
  other, and a result too large to show, naming each field as the window
  shows it (it printed -100.0, nan or inf cells/µL, or quoted internal
  parameter names). Panel check: a similarity threshold that is not above
  0 and at most 1 gets a message and the last check stays (it was reset to
  the default). A decimal in a whole-number spin box (Cluster…
  metaclusters or neighbours, Bead tracking baseline runs, and every other
  `IntVar` box read through `dialog_inputs`) is refused as "must be a whole
  number" instead of being cut down (2.5 ran as 2). Compare embeddings'
  Cells to embed box goes down to 50, what Run accepts. Pipeline workspace:
  Neighbors, Resolution or Max events that cannot be used is named and
  nothing runs, is saved as a recipe or starts a batch (inf or 1e999 raised
  an error, a word kept the old value, Max events -5 meant all events);
  Group params… does the same for its boxes, an empty box inherits the run
  bar, and it has a Cancel button.
- **Export to a folder that cannot be written says so** in Trajectory
  (Trends CSV…, Prism XY…, Export figure…), Annotate (Export MEM CSV…), the
  FlowSOM tree (Export figure…) and the layout editor (Save layout…),
  instead of an unhandled error and the "Something went wrong" window.
- **Open analysis windows follow the editor.** Statistics (both tabs),
  Marker expression, Plate view, Kinetics, the Saturation report, Sample QC
  and Methods & provenance now recompute by themselves half a second after
  a gate, sample, tick, data or (for Statistics) GeoMean / rCV preference
  change, instead of showing the numbers from when they opened until
  Refresh. A burst of edits makes one refresh, a zoom or axis change
  recomputes nothing, a minimised window catches up when shown again, and
  Statistics recomputes only the tab on screen. Plate view and Kinetics
  offer gates drawn after they opened. Sample QC with fewer than two ticked
  samples says so instead of keeping the old map. When Kinetics' Bins,
  Baseline ends at or Stimulus at holds text Plot would refuse (half-typed,
  say), a refresh keeps the last plot and table and the status line names
  the box; it opens no message and uses no default in its place.
- **Marker expression: every box takes effect at once.** Marker,
  Population, Group by, Test, Paired and Tokens (on Enter, or on leaving
  the box changed) recompute without Update, and the Plot box redraws
  without recomputing; before, the plot, summary and Prism export stayed on
  the old choice.
- **Kinetics' Export traces names the statistic the traces were computed
  with**, not the Statistic box changed since without Plot (the plot's axis
  too).
- **Quick preview redraws when X or Y changes**, without Plot. A
  threshold box that is not a number then keeps the last plot and is
  named on the status line; Plot still asks about it in a message.
- **Downsample "Display + data" then "Display only" no longer says
  "Downsampling off"**; the status says the data are whole again and the
  plot still shows a subsample.
- **Highlight gated / Filter to gated with no gate to act on:** Ctrl+2 /
  Ctrl+3 say there is no gate and leave the display on All events (the
  status said the mode was set), View > Display greys both entries, and the
  main radios are greyed on a fresh, empty editor too.
- **On macOS, Command+C / X / V copy, cut and paste in the gate list and on
  the plot, and Command+Z / Shift+Z / Y undo and redo.** They answered only
  to Control there. Control still works on a Mac, and Windows and Linux are
  unchanged (Command is not bound there: X11 reads it as Alt). The layout
  editor and the other editor shortcuts already took Command; all of them
  now share one helper.
- **Number boxes say what is wrong instead of guessing.**
  - *Max points* refuses text that is not a cap (words, nan, `1e400`, which
    raised an error, negatives, 0 and anything under 1,000) on the status
    line, and the box goes back to the cap in use; before, these quietly
    meant 60,000, 1,000 or no cap. A value typed and left (click elsewhere)
    is now applied, not only on Enter. A session saved with 0 (no cap)
    opens with All.
  - The axis ⚙ dialog refuses an infinite Min or Max (`inf`, `±1e400`)
    instead of closing and ignoring the range.
  - Quick preview refuses a threshold that is not a number, naming the box,
    instead of drawing the plot without the line.
  - Generate synthetic dataset names each field by its label ("Events per
    sample", not `'n'`), refuses a negative seed on the form, and caps the
    fields (events at 5,000,000 per file, donors, replicates and samples at
    50) so one request cannot fill the memory.
  - FMO gating ▸ Compare thresholds says "percentiles must be numbers from
    0 to 100, separated by commas" instead of Python's conversion error.
  - Calibration ▸ Fit names each line it left out (not a number, no value,
    or not positive on log-log) instead of fitting the rest without a word.
  - Spectral unmixing names a typed detector the controls do not have, and
    which controls, before anything runs, instead of dropping it.
  - When the compensation editor refuses a bad cell, the main status line
    says the matrix was not applied, instead of keeping an earlier
    "Applied 3×3 matrix…".
- **Windows and status lines follow what changed.**
  - The layout editor redraws its page within about a second when a gate
    it shows is added, moved or deleted in the main window; it
    redrew only on ⟳ or F5. It checks the gates once a second while open,
    and redraws only the items whose gates changed.
  - Tools > Files & checks reads "Stop watching folder" while a folder is
    watched. A watched folder that is moved or deleted stops the watch
    and the status line says so; it kept reading "Watching ...".
  - Help > Check for updates no longer leaves "Checking for updates…" in
    the status line when the check can't reach GitHub or fails.
  - Closing the Voltage optimization window puts back what the main
    status line said before it opened, unless something wrote there since.
  - Calibration: switching Log-log / Linear after a fit fits again with
    the new model; the result line and Add MESF column used the old fit.
  - Tools > Undo batch normalization and Undo bead normalization grey out
    the Restore / Undo button of the open CytoNorm or Bead normalization
    window.
  - Debarcode: Rescale per sample assigns again, as the cutoff does, and
    choosing another sample clears the last sample's yields and plot.
  - Gaussian clean-up: Keep within updates the counts when the box loses
    the focus, after a short pause in typing, and before Add clean-up gate
    adds a typed value; only Return did.
  - Proliferation fits again as soon as the dye channel, population,
    undivided peak or generations change, and a setting it can't fit
    clears the old fit instead of leaving it on screen.
  - Annotate recomputes the MEM table when the cluster column or the MEM
    threshold changes, and Assign names the column the box shows; it
    named the column last computed.
  - Trajectory says when Root marker, Root end or Neighbors changed since
    the last Compute (computing stays on the button, as it can be slow).
  - Zooming out on a log-x histogram stops at four times the plot as
    drawn, as on other plots. A histogram's range there starts below zero,
    which the log axis read as 1e-1000, so the cap never held (about 80
    wheel steps reached 1e275). A limit at or below zero now counts as
    the smallest positive value, as matplotlib's own log autoscale does.

## [3.0.0] - 2026-11-04

Still a public beta. A new major version because some default results,
menus and Python API names changed since 2.8.0: figure exports are
transparent by default, rCV and rSD default to the median-absolute-deviation
form (FlowJo's form stays in Preferences > Statistics), each tray tab keeps
its own gates, Frequencies is a tab of Statistics, the Tools, File and Edit
menus and the right-click menus are grouped into submenus, the Python API
pairs channels across samples as the command line does, `write_fcs` takes
`(df, path)`, and several names are deprecated (they still work, with a
warning). It also carries the fixes from a sweep of every button and input.
Sessions saved by 2.x still open. Everything since 2.8.0 is listed below.

### Added
- **Remove from tab, beside Remove from session.** On a tab other than All,
  the Samples & Gates tray had only one remove action you could see: the
  Remove button and the sample's right-click *Remove sample*, which unload
  the sample from every tab. (Remove from this tab sat lower in the menu,
  among the tab entries.) Now a *Remove from tab* button sits next to
  *Remove* (greyed out on the All tab). The sample right-click menu lists
  *Remove from this tab* right above *Remove from session (all tabs)*, and
  the trial menu *Remove trial from this tab* above *Remove trial from
  session (samples + gates)…*. Removing from a tab keeps the sample loaded,
  with its gates, in the All tab and any other tab that has it, and the
  status bar says what the tree no longer shows (a gate stays when the tab
  shows all of its sample's gates, or a listed gate above or below it).
  Both buttons have hover tips, and the right-click entries show their help
  in the status bar; a picked entry's result is no longer replaced by the
  old status text when the menu closes after the command runs.
- **A sample removed from the session leaves every tab.** Before, the tabs
  kept its name, so a file loaded again under that name reappeared in the
  tabs the old one had been in.
- **Faster Gaussian KDE density, as a choice (Preferences > Performance, off
  by default).** The editor's "True Gaussian KDE (slow)" plot option takes
  seconds per redraw, and Quick preview evaluates the exact KDE of every event
  against every event, which can take minutes on a large file. With the new
  box ticked, both compute the same kernel and bandwidth on a fine grid
  instead (`openflo.density.binned_kde_eval`): milliseconds, with densities
  within 0.5% of the exact peak and colours within half a colour-map step.
  Off, every density is exactly as before. The standard density plot was
  already binned and does not change. Library calls take it as
  `kde_density(..., binned=True)` and `preview.density_scatter(...,
  binned=True)`.
- **Clear message on an unsupported Python.** OpenFlo supports Python 3.11
  to 3.14, and the README now says so. FlowUtils has no Python 3.15 download
  yet, so on 3.15 pip tried to compile it and stopped with a compiler error
  on machines without C build tools. `setup.sh` and `setup.bat` now skip a
  Python 3.15 or newer with a message saying why, try the supported versions
  by name (`python3.14` ... `python3.11`, `py -3.14` ... `py -3.11`), and
  otherwise fetch Python 3.12 through uv as before. An existing `.venv` made
  with an unsupported Python stops setup with a message to delete it, instead
  of a pip failure. The `py -3.x` probes cannot make the Python install
  manager install a missing version. `requires-python` stays uncapped.
- **Hover tips on every control.** Many controls had none: the layout
  editor's item and colours dialogs, the compensation optimizer, the log pane,
  the histogram sliders, the first-run buttons, and the dialogs built inside
  the editor (gate coordinates, auto-clean settings, channel transforms, copy
  gates, boolean and combination gates, template apply, annotate, cell cycle,
  cluster, close and clear-all choices) and the Pipeline Workspace's Group
  params, Markers and results viewer. Each says what the control does and what
  changes. The tooltip tests now open every window class and every inline
  dialog, and fail on any actionable control without a tip.
- **Westgard R-4s within a run.** Tools > Bead tracking can log two or more
  bead levels per run (pick one population per bead peak, say dim and
  bright); each level is its own column, `<channel> @ <level>`, with its own
  baseline. R-4s now rejects a run when one level is beyond +2 SD and another
  beyond -2 SD in that run, Westgard's published form, and every level logged
  in the run shows it. The check across two runs in a row stays on by
  default, so a one-level log keeps a range check; Preferences > Statistics,
  "Westgard R-4s: literature form only (within run)", turns it off. The
  window says which form judged the chart. One-level logs load and judge as
  before.
- **`openflo.channel_names.is_time_channel(name)`** answers "is this the
  acquisition-time channel?" in one place. Bead normalization, derived
  kinetics, saturation, debarcoding and channel classification all ask it;
  before, they used pipeline's private regex or their own copy of it. The
  answer is unchanged for every name.
- **Fast graph in the Cluster dialog and on the command line.** The
  Pipeline Workspace's opt-in "Fast graph" box (Leiden only) is now also in
  Analyze > Cluster, and `openflo-run --fast-graph` does the same with
  `--cluster-method leiden`. It links only each cell's actual nearest
  neighbours, as PhenoGraph and Seurat do: clustering runs about 6-9x
  faster but the clusters differ, so it stays off by default and every box
  carries the same hover tip saying so.
- **Nine more lists scroll with the mouse wheel.** Annotate populations,
  annotate clusters, combination gates, copy gates, boolean gate, apply
  template, FMO gating, clustering markers and run results now use the
  shared scrolling panel: the wheel scrolls the list, the window opens tall
  enough for every row when the screen allows, and a long list scrolls
  instead of growing past the screen. Closing any window with a scrolling
  list (these nine, Preferences and the others that already had one) with
  Escape or Enter while the pointer is over the list no longer leaves the
  wheel bound to it (the next wheel turn raised an error).

### Changed
- **Figure exports are transparent by default.** PNG, SVG and PDF exports
  start on a transparent background everywhere: every Background box, the
  main plot image, Copy figure, the layout editor (whose batch PDF now also
  clears the plot faces), the volcano plot, the HTML report, workspace runs
  and the command-line plots. White, Dark and Translucent are still offered.
  A JPEG cannot be transparent, so it is saved on white (dark for a dark
  plot). The Windows clipboard bitmap is laid on white; programs that paste
  the PNG keep the transparency. A transparent export keeps the plot's own
  colours, so a dark-theme plot has light labels (pick Dark for a solid dark
  background). The layout editor's batch PDF now honours Translucent like
  its other formats.
- **Frequencies is a tab of Statistics.** The two windows showed the same
  Count / %Parent / %Total numbers, one as a table and one with the samples
  split into groups and compared. Statistics now has a Table tab and a
  Frequencies by group tab (built the first time it is shown), the side
  panel has one Statistics button, and Analyze > Frequencies… opens
  Statistics on the Frequencies by group tab. The comparison, its tests
  and its exports are unchanged; its controls are on three short rows so
  they fit the Statistics window, and the tab has its own Close button. A
  gate dropped on Statistics shows the Table tab, where it is added.
  `ui_frequency.FrequencyComparisonWindow` is now
  `ui_frequency.FrequencyPanel(master, editor)`.
- **Shorter sample and gate right-click menus, nothing taken away.** The
  sample menu had 21 entries in a flat list; its top level is now *Copy
  sample (Ctrl+C)*, *Paste (Ctrl+V)*, *Copy for… ▸*, *Move to another
  window*, *New gate ▸*, *Sample info ▸* and *Remove ▸*. *Copy sample* copies
  the sample with its gates: *Paste* loads it in another OpenFlo window, or
  puts it (with its gates) on the open tab of this one. *Copy for… ▸* holds
  the other ways to copy: to another window with or without gates (file path
  only), to another tab, the gates only to other samples, and the
  samples' on/off state to other tabs. The color, note and set-aside entries are under
  *Sample info ▸*; *Remove ▸* holds Clear gates (keep sample), From this tab
  and From session (all tabs). The gate menu's top level is Copy, Cut,
  Paste, *Edit ▸* (coordinates, re-place on each sample, color, auto-clean
  parameters), *New gate ▸*, Backgate, Export population as FCS, *Tabs ▸*
  and Delete gate. Every entry, in every submenu, shows its help in the
  status bar while hovered.
- **Ctrl+C on a sample row copies the sample with its gates.** Before, it
  copied only the file path, though the menu called it "Copy gates". The
  file path is still one click away: *Copy for… ▸ Another window, without
  gates (file path)*, which also copies every selected sample's path, not
  only the first. *Paste sample(s) from another instance* is folded into
  *Paste*, which takes whatever was copied last (gates, samples or FCS
  paths); the empty-space menu still lists it, as *Paste sample(s) from
  another window*. The Pipeline workspace's right-click menu uses the same
  words: *Copy sample (with gates)* and *Move to another window*.
- **Tools, File and Edit menus in submenus.** Tools had 30 entries in one
  list; it now has six submenus: *Compensation & spectral*, *Channels*,
  *Normalize & clean* (with *Mass cytometry* inside), *Figures*, *Panel &
  instrument QC* and *Files & checks*, then *Templates* and *Save
  template…*. The seven exports of File are under *File > Export* (FlowJo
  workspace, Gating-ML, gate list, plot image, populations, populations of
  all samples, HTML report); *Copy plot to clipboard* stays in File. The gate
  tools of Edit (singlet, FMO, auto-clean, boolean, combination, coordinates,
  re-place) are under *Edit > Gates*. Keyboard shortcuts are unchanged, the
  user guide and the messages that name a menu give the new paths, and every
  submenu shows its entries' help in the status bar.
- **The layout editor stays responsive while a page draws.** Each item's
  pixels are now made on a background thread, one item at a time, instead
  of on the window thread, and the on-screen preview no longer compresses
  each item to PNG first (that step cost as much as the drawing). An item
  being redrawn keeps showing its last image, or "drawing…" when it is new,
  until its new image arrives. Building each plot still runs on the window
  thread, because it borrows the main window's plot settings for a moment.
  One item draws in the background at a time, and matplotlib's mathtext
  parser (tick labels such as 10^3), which is not safe to use from two
  threads at once, now parses one label at a time. Exported files (PDF, PNG, SVG, TIFF, PowerPoint) are unchanged, byte for
  byte.
- **Seventeen error handlers catch only the error they were written for.**
  Seven that guard against a Tk window or widget that is already gone now
  catch only Tk's own error, and ten around one file read or write catch only
  file errors (plus a malformed file, where the contents are parsed): the
  progress strip, the editor's drain timer, Escape-to-close, the tab
  selection, the theme recolouring, the cross-window move marker, the error
  report keymap, the windowed launch's log file, preferences, session locks,
  sessions, labels files and compliance records. A missing, unreadable or
  malformed file and a closed window are handled exactly as before; any other
  error is a bug and is now reported instead of silently skipped.
- **Parallel workers start fresh on Linux too.** The command line's
  per-sample workers (`--workers`) and `openflo-compare`'s workers were forked
  from the running process on Linux, copying it with whatever locks its
  numba, BLAS or plotting threads held; Python 3.12 warns that such a child
  can hang, and Python 3.14 stops forking by default. They now start as fresh
  processes, as they already did on Windows and macOS and as the group UMAP
  pool did. The output files are unchanged. Each worker now also takes the
  run's log level and format (`-v`, `-q`), UTF-8 console output, the chosen
  `--palette` and the headless plotting backend from the main process; on
  Windows and macOS the workers' log lines and palette were lost before.
  A script that calls `openflo.cli.run(..., workers=2)` (or more) must now
  put that call under `if __name__ == '__main__':` on Linux too, as Windows
  and macOS already required; without it each worker re-runs the script and
  the samples fail.
- **PhenoGraph's progress lines go to the log.** Every PhenoGraph clustering,
  joint clustering included, printed seven unlabelled lines ("Finding 30
  nearest neighbors ...", "PhenoGraph completed in 0.47 seconds") to stdout,
  which `--quiet` could not silence. They are now DEBUG records on the
  `openflo.cluster_graph` logger: hidden by default, shown with `-vv`.
  Anything else phenograph prints (its Louvain failure diagnostics, such as
  "stderr from convert: ...") is logged as a WARNING, so it is still shown.
  Prints from other threads, and phenograph called outside OpenFlo, are
  untouched.
- **rCV and rSD default to the robust-statistics form.** The default robust
  SD is now the median absolute deviation times 1.4826022 (the literature
  standard, which tolerates up to half the events being outliers) instead of
  FlowJo's half 15.87-84.13 percentile range, so rCV and rSD values change on
  skewed populations (a log-normal with sigma 0.8 reads 74% instead of 89%).
  To match FlowJo, pick its form under Preferences > Statistics; scripts can
  pass `stat_forms=gating.FLOWJO_STAT_FORMS`. GeoMean keeps FlowJo's form,
  the more accurate one on compensated data.
- **The Sample QC map no longer depends on the scikit-learn release.**
  scikit-learn 1.9 changed MDS defaults (one start instead of four) and 1.10
  changes its starting layout, so with 1.9 installed the map already came out
  differently. OpenFlo now spells out scikit-learn 1.8's settings, so the map
  is the same on 1.7 to 1.9 as on the pinned 1.8 (unchanged there), and the
  three FutureWarnings are gone.
- **The Workspace names gates as Statistics does.** A Workspace item's gate
  path now shows each gate's label or name, as the Statistics and
  Frequencies tables do, and shows a gate's bounds only when it has neither.
  Output file names (built from the gate id) are unchanged, and a recipe
  saved earlier keeps the label it was saved with.
- **Two library warnings are logged, not printed.** Shared clustering's note
  on how channels were matched across samples, and the comparison's
  "[compensation skipped]" line, now go through Python logging with the same
  wording: on stderr, with the CLI's time and level prefix, and still shown
  with `-q`. The app's log pane shows them as before. Callers of the library
  can now silence or capture them with `logging`.
- **More time checks recognise any time-channel name.** The auto-clean
  viability-channel menu, the FlowJo export's "nothing lies below 0 s" check
  on a lower gate edge, and FCS $PnE/$PnG decoding now ask
  `is_time_channel`, so a time channel named like `Time (s)`, `HDR-T Time`
  or `TIMESTAMP` is treated the same as one named `Time` (left out of the
  menu, its 0 s edge left open, never log-decoded). $TIMESTEP scaling and
  the FlowJo axis rule still match only a channel named `Time`, since
  FlowJo's behaviour was measured on that name only. Files whose time
  channel is named `Time` see no change.
- **A workspace run writes its per-event table as a binary file.** Each run
  unit's `<label>_events.csv` (markers, cluster, source tags, embedding
  coordinates) is now `<label>_events.npz`, the session sidecar format:
  about 0.2 s a sample where the CSV took about 10 s, with every value kept
  exactly. **Results… → Load in editor** and **File → Load processed data**
  read it, with its transform record. Tick **Also write events as CSV** in
  the run bar (off by default; a workspace or recipe saved before it reads
  as off) to get the CSV beside it as well, for Excel. A table holding a
  column the binary file can't carry is written as the CSV alone, as before.
  The `_events.csv` of earlier runs still loads as it did.
- **The full CI matrix runs on the public mirror.** Tests with the GUI on
  Linux, Windows and macOS, the type check and the install checks now run on
  openflo-public, where runners are free: push a scrubbed export of your
  committed tree with `python scripts/publish_public.py --ci-branch <name>
  --push` and check the result with `python scripts/publish_public.py
  --ci-status`. CI on the private repository runs lint and the privacy gate
  only; "Run workflow" still runs the full matrix there by hand. A release is
  built only after a green mirror run for the same tree, instead of running
  the matrix again on the tag.
- **`write_fcs` takes `(df, path)` everywhere.** `openflo.write_fcs` (the
  same as `openflo.pipeline.write_fcs`) took `(path, df)` while
  `openflo.fcs_export.write_fcs` took `(df, path)`. Both now take
  `write_fcs(df, path)` and share one writer; `fcs_export.write_fcs` gains a
  `channels=` keyword that selects and orders the columns written. The old
  `write_fcs(path, df)` order still works on both, with a
  DeprecationWarning; any other pair of arguments raises TypeError. Through
  the shared writer, `openflo.write_fcs` now leaves `$PnS` blank where a
  label only repeats the channel name, and logs a warning when it zeroes
  non-finite cells.
- **Group colours no longer load Tk.** The group palettes (Okabe-Ito and
  classic tab10) and their colour logic moved from `theme` to the new
  Tk-free `openflo.group_palettes` module (`palette_colors(name)`,
  `n_group_colors(n, name)`), so `pipeline.categorical_cmap` and the plots
  that colour by group work without tkinter. `theme.group_colors`,
  `theme.categorical_colors` and `theme.OKABE_ITO` / `theme.TAB10` still
  exist and still follow the View → Group colors preference. No colour,
  behaviour or number changes.
- **The Pipeline Workspace's job child loads no Tk and reads no
  preferences.** The panel runs each unit as `python -m
  openflo.workspace_run` (the Tk-free run module) instead of `python -m
  openflo.workspace`, which still works for scripts that call it. The panel
  reads the View → Group colors choice and passes it to the child as
  `cfg['group_palette']`, so the by-group / by-sample embedding plots draw
  the same colours as before. The only difference: `workspace_run.compute_run`
  called directly from Python without `group_palette` in its config colours
  those plots with the default Okabe-Ito palette, where it followed the
  preference before (it differs only if you had chosen Classic). The key is
  not stored in workspace files or recipes.

### Deprecated
- **Names that said the same thing three ways.** `spectral_af.af_signatures`
  takes `max_events=` like the rest of OpenFlo; `n_max=` still works, with a
  DeprecationWarning. The editor mixins `editor_combos.CombinationsMixin`
  and `editor_console.ConsoleLogMixin` are `CombosMixin` and `ConsoleMixin`,
  named for their modules; the old names still work, with a
  DeprecationWarning. Window figure exports are all `_export_figure` and
  table exports `_export_csv`; a new `vague-name` check (BP11) stops
  `_export_png`, `_num` and similar names coming back. The editor's
  plot-cache and auto-clean state drops its `_pc_` / `_ac_` prefixes for
  `_plotcache_` / `_autoclean_`, and the check flags those prefixes too.
  Passing both `max_events=` and `n_max=` to `af_signatures` raises
  TypeError instead of `n_max` quietly winning. No behaviour or numbers
  change otherwise.
- **Unused public names.** `pipeline.wsp_dependent_name`,
  `pipeline.SCATTER_KEYWORDS`, `gatingml.is_gatingml`, `scales.scale_label`,
  `theme.PLOT_DARK_THEMES`, `fixes.KINDS`, `fixes.MODES` and
  `ui_mass_cytometry.BEADS_LABEL` are used nowhere in OpenFlo. They still
  work, with a DeprecationWarning, and will be removed in a future release.
- **Private helpers other modules use have public names.** The pop-up
  figure theme helpers are now `theme.dialog_dark_on` and
  `theme.theme_figure_dark`, with `theme.match_dialog(fig, widget)` doing
  both; `ui_figure_window.FigureWindow`, `editor_session.frame_digest` and
  the .wsp helpers compare.py shares (`pipeline.WSP_BOOLEAN_OPS`,
  `scale_time_coords`, `wsp_axis_floor_lo`, `wsp_axis_floors`,
  `wsp_comp_channels`, `wsp_ellipse_gate`, `wsp_polygon_edge_axes`) drop
  their leading underscore. The old names still work, with a
  DeprecationWarning. No analysis numbers change.
- **Shared clustering out of the CLI.** The clustering every sample of a
  comparison shares, and the channel matching by antibody label it uses,
  are in the new Tk-free module `openflo.shared_clustering`
  (`cluster_settings`, `cluster_by_method`, `shared_cluster_labels`,
  `shared_pool_cap`, `equal_quota`, `align_shared_channels`, `fold_label`,
  `fluor_tokens`, `label_key`), so `FlowExperiment.cluster_jointly` and
  `align_fluor_labels` no longer import `openflo.cli` (and with it
  matplotlib.pyplot and its thread caps). The old `cli` names still work,
  with a DeprecationWarning. No behaviour or numbers change.
- **openflo-run's gate reading out of cli.py.** Parsing `--gates`, reading
  a `--gates-from` file and picking `--gate-population` are in the new
  module `openflo.cli_gates` (`parse_gates_arg`, `read_gate_file`,
  `session_gates`, `population_gates`, `gate_name`,
  `pipeline_gate_transforms`, `pipeline_transform_specs`,
  `data_units_to_stored`), the first step of splitting cli.py. The old
  `cli` names still work, with a DeprecationWarning. No behaviour or
  numbers change.
- **openflo-run's batch unmixing out of cli.py.** `--unmix` runs from the
  new module `openflo.cli_unmix` (`run_batch_unmix`, `load_unmix_controls`,
  `write_unmix_qc`). `cli.run_batch_unmix` still works as before; the old
  private helper names work with a DeprecationWarning. No behaviour or
  numbers change.
- **openflo-run's sample lookup and .wsp export out of cli.py.** Normalising
  the groups spec and finding each sample's FCS file are in the new module
  `openflo.cli_samples` (`normalise_groups`, `fcs_path`, `scan_for_token`,
  `find_unstained`); `--export-wsp` runs from the new module
  `openflo.cli_wsp` (`export_pipeline_workspace`, `build_export_gate_list`,
  `own_spillover`). `cli.fcs_path` still works as before; the old private
  names work with a DeprecationWarning. No behaviour or numbers change.
- **openflo-run's run manifest out of cli.py.** Writing
  `run_manifest.json` (each input and output file with its size and
  SHA-256) is in the new module `openflo.cli_manifest`
  (`write_run_manifest`, `run_input_files`, `file_entry`, `sha256`,
  `MANIFEST_PACKAGES`). `cli.MANIFEST_NAME` still works as before; the old
  private names work with a DeprecationWarning. No behaviour or numbers
  change.
- **`safe_filename` is three names now.** Three functions shared the name
  and turned a name into a file name by different rules. Each keeps its
  rules under a name that says what it is for: `cli.output_name` (CLI
  output folders and files), `fcs_export.population_file_stem` (exported
  .fcs files) and `layout_page.layout_file_part` (exported layouts). The
  old `fcs_export.safe_filename`, `layout_page.safe_filename` and
  `cli._safe_filename` still work, with a DeprecationWarning. No file names
  change.
- **`ui_logic.should_use_dark` is now `plot_is_dark`.** The old name still
  works, with a DeprecationWarning. Theme keys are named in `ui_logic`
  (`THEME_LIGHT`, `THEME_DARK_WINDOWS`, `THEME_ALL_DARK`, `THEME_DARK_PLOT`),
  with `DARK_PLOT_THEMES` and `DARK_WINDOW_THEMES`; saved keys are unchanged.
- **Re-exports kept only for tests.** `gui.savefig_background` (use
  `theme.savefig_background`) and `theme.EXPORT_DPI_CHOICES` (use
  `layout_page.EXPORT_DPI_CHOICES`) still work, with a DeprecationWarning.
  The private `gui._LOAD_POOL_SIZE` re-export is gone; it lives in
  `editor_loadpool`.

### Fixed
- **macOS: a window with a scrolling list no longer hangs on opening.**
  On the Mac, Tk passes every resize on to the list inside, so a list that
  gave up height to keep its window's buttons visible asked for it back and
  the window resized for ever. The reduced height now stays put.
- **The side panel's tray buttons wrap onto two rows when one row would be
  too wide.** Adding Remove from tab made the row about 570 px on macOS
  (and wider than the panel in the app's own theme on Linux), squeezing the
  plot. They are laid out again when the theme changes.
- **Revealing the Pipeline Workspace gives it its full width.** The divider
  was placed without its own width, so the workspace opened a few pixels
  narrower than its controls needed.
- **macOS: the keyboard's delete key deletes.** It sends BackSpace on the
  Mac, which the selected gate (on the plot or in the gate list), a layout
  item and a pipeline item now answer to.
- **Typing in a layout editor box no longer deletes the selected item.** The
  delete key removed the selected page item even while you were typing in
  one of the editor's boxes, on every platform.
- **Building from source asks for setuptools 77 or newer.** The build said
  68 was enough, but setuptools older than 77 cannot read the project's
  license field, so a build with one of those stopped with an error.
- **Windows: running samples in parallel from a script no longer stops on
  a character.** The parallel runner's console lines used "≤", "→" and
  similar symbols, which a Windows console or redirected output (cp1252)
  cannot print, so a script calling it directly stopped before the first
  sample. They are plain text now. `openflo-run` was not affected.
- **Max points is per sample in every mode.** Pseudocolor capped the total,
  so each of three samples drew about a third of what its row said. With
  Downsample off, pseudocolor now draws every event of every sample, which
  is slower with many large samples (10 x 200,000 events: about 8 s).
- **The Color box is greyed out where it does nothing** (pseudocolor,
  contour, histogram), with a tip saying why.
- **Zoom follows the axis scale.** +/−, Ctrl+/−, the View menu and the
  mouse wheel zoomed in linear steps on a log axis. Zooming out stops at
  four times the plot as drawn (log, symlog and asinh limits overflowed
  after about 20 wheel steps).
- **Delete and Ctrl+C/X/V work after a click on the plot**, not only when
  the gate list has focus. Any other widget keeps the keys (a focused
  button no longer deletes the selected gate), and Ctrl+Z in a spin box no
  longer undoes a gate change.
- **Find says when nothing matches.** A right-click still ticks its row's
  sample on (the active sample is always on the plot), and the menu's
  "On/off state, to other tabs" and "Copy for… > Another tab" now use the
  on/off state from before the click, so they can push "off". Copy gates with
  nothing ticked stays open and says so; the Cut and Copy gates tips and
  status lines say what really happens (Cut removes at once, Ctrl+Z puts it
  back; Copy gates updates a target's same-name gate). Remove with nothing
  selected says so.
- **Cell cycle says when a channel has no usable G1 DNA peak** (a peak
  wider than CV 15 %, such as a scatter channel's bell) instead of
  reporting G1 100 %; DNA-aneuploid histograms are still fitted. Its DNA
  channel list leaves out cluster, embedding, phase and Time columns.
  Proliferation starts on the selected gate. The Compare embeddings Run tip
  says it shows a figure. The Group comparison result box is read-only
  with a hint.
- **Statistics keeps every button visible at its minimum size.**
- **Layout editor:** a Resolution change or page rename is its own undo
  step; Edit…, Duplicate and Delete are greyed out with nothing selected;
  channel statistics with no Channel give a warning.
- **Background "Dark" exports a dark figure** in the light theme too, in
  every window with that box, which now has a tip. Quick figure grid names
  the Channel pairs it can't find instead of swapping in the current axes,
  and the box has a tip. In a pair, an "x" between two channel names
  (FSC-AxSSC-A) still works, but no longer splits a name or label that
  holds an x (FLX-A).
- **Help:** Online documentation says when no browser opened, with the
  address; a second F1 raises the open guide.
- **A `nan` or `inf` compensation cell no longer wipes the data.** The
  Compensation window refused only words; `nan` and `inf` were applied and
  turned every fluorescence value into NaN, with no way back short of
  reloading the file. The window now refuses them, naming the cell by its
  channels, and the library refuses a non-finite matrix too. The window
  reports what Apply really did instead of always saying "Applied.". An FCS
  whose `$SPILL` holds such a cell (or a session matrix that does) loads
  uncompensated with a load note, like any other malformed matrix, and the
  `--export-wsp` workspace carries no matrix for it (it wrote the `nan`).
- **Remove sample from the session asks first.** It named no sample and
  could not be undone; it now names the sample(s) and their gate count and
  points to Remove ▸ From this tab (No is the default answer). The Delete
  key on a trial row now clears the trial's gates (like Edit > Delete gate)
  instead of removing its samples.
- **Reopening a session highlights the saved sample.** The first sample to
  finish loading could stay the active one and be ticked again, so the next
  gate went to the wrong sample.
- **Behaviour change: FlowJo .wsp export writes real event counts** (the
  file's event total on each sample, the Statistics count on each
  population) instead of `count="0"`. A population whose count can't be
  computed gets no count attribute, and neither does any population of a
  sample whose loaded events are only part of its file (QC, downsampling),
  since FlowJo counts the whole file.
- **Plate view reads NA** for a population that cannot be computed, in the
  view and its CSV, instead of 0.
- **The Cluster dialog checks "Events / sample: Custom…"** (a whole number of
  at least 100); 0 or a negative number used to cluster one event.
- **A phrase, a negative number or a large seed no longer crashes Leiden and
  PhenoGraph** (#183). The seed is folded into leidenalg's signed 32-bit
  range where it is handed over; seeds below 2^31, and every other engine,
  give exactly the same results as before.
- **Annotate "Assign names to populations" is one undo step**, as its tip
  says; Ctrl+Z used to undo the clustering import instead.
- **Each tray tab keeps its own gates.** A gate drawn, moved, switched off
  or deleted in one tab changed the same sample in every tab, because the
  tabs only chose which samples to show. Each tab now holds its own copy of
  its samples' gates: a new or duplicated tab starts from a copy, Copy to
  tab and Apply to other tabs copy the rows' gates into that tab (leaving
  gates it shows as they are there), and Undo goes back to the tab the
  change was made in. A session saves each tab's gates. A session saved
  before this gives every tab a copy of its gates when it opens, with
  nothing to confirm. A tab's members also follow its gates' new ids when a
  session reopens, so a tab no longer loses a gate after one was deleted.
  The session's top-level gates (what the command line and other tools
  read) are those of the tab that was selected when it was saved; each
  other tab's are saved with that tab.
- **Frequencies: the Metric box redraws, and the window no longer looks
  stuck.** Picking %Total or Count left the plot and summary on %Parent until
  Update was pressed; the status bar said "Computing frequencies…" after the
  numbers had arrived; and a group of one sample showed its SD as "nan",
  now NA.
- **Frequencies: Update recomputes.** It only regrouped the numbers collected
  when the window opened, so after a gate edit the plot, the tests and every
  export kept the old counts until the window was closed and reopened. It
  now collects again from the current gates and keeps the chosen population.
  A grouping that leaves no sample now clears the summary too, which used to
  keep (and Stats summary… save) the previous test result.
- **Statistics: a slow, older computation no longer overwrites a newer
  table.** With a large sample, quick toggles or Refresh could end with the
  older request's columns and pre-edit counts on screen and in the exports.
  Only the newest request fills the table now (in both tabs). The Clear
  button's tip now says what Clear does: it empties the table and keeps it
  empty.
- **A broken audit trail no longer hides a saved export.** Population
  annotation, Debarcode's Save each as FCS, and Spectral QC's report and
  figure exports recorded the export with no guard, so a failure there
  raised after the file was written and the window never said it was saved.
  They, the Frequencies window and the layout editor now record through the
  same helper as the other results windows: the file is reported as saved
  and the failure is noted in the log as "recording the export in the audit
  trail". The audit entries themselves are unchanged.
- **PhenoGraph clustering no longer forks the running app on Linux.** With
  more than one clustering core, PhenoGraph built its graph in a pool of
  processes forked from OpenFlo, copying the app with whatever locks its
  other threads held at that moment, so a run could hang (Python 3.12 warns
  about exactly this). OpenFlo's PhenoGraph runs now build that graph in
  freshly started processes, as many as the cores asked for rather than
  every core, and sort the clusters without a pool. The clusters are
  identical. Starting those processes adds a second or two to each run with
  more than one core. A script that clusters with more than one core must
  now keep its code under `if __name__ == '__main__':`; without that guard it
  stops with an error that says so. The test suite now fails any test whose
  code forks outside PhenoGraph, in place of a warning filter that also hid
  OpenFlo's own.
- **The compensation optimizer warns when it skips a single stain.** A
  control it could not read, one missing its own channel, one with too few
  usable, positive or negative events, and one whose positive and negative
  events did not differ were logged only at INFO, which the log pane hides, so
  the matrix came back with that row uncompensated and no word why. Each is
  now a WARNING naming the channel, the file and the reason.
- **`scripts/theme_audit.py` no longer passes when its setup fails.** A live
  theme switch or test-sample load that raised was swallowed, and the walk then
  reported "OK" on a window that was not in the theme it claimed to check. It
  now exits 2 with the failed step and the error.
- **FMO gating now names a channel it could not gate.** When a cutoff
  could not be computed (no FMO events inside the selected parent gate, no
  finite values in the channel, or any other error), the channel got no gate
  and the error went only to the console; with one channel mapped, the status
  even said "No FMO mappings chosen". The status now lists each such channel,
  its FMO and the reason, and the error is noted in the log. Other channels
  still get their gates.
- **A failing autosave now tells you.** The 5-minute autosave only printed a
  failure to the log, so a full disk or a read-only folder could leave hours
  of work unprotected with no sign in the window. Each failure now shows in
  the status line, and after two failures in a row one warning says that a
  crash would lose the work and suggests File → Save session. The warning is
  not repeated on later ticks; it comes back only after an autosave has
  worked and a new run of failures starts.
- **Cancelling a close whose save failed keeps OpenFlo open.** When the
  save at close failed, the message said to cancel the close but had only an
  OK button, and the app closed anyway, losing the unsaved session. It now
  asks "Close anyway?" with No as the default; No keeps OpenFlo open and
  working (sample loads still waiting resume) so the session can be saved
  elsewhere.
- **The FCS metadata inspector's voltage and gain columns were always
  blank.** It looked up `$P1V` / `P1V`, but the FCS reader returns keywords
  lowercase without the `$` (`p1v`); it now matches any spelling.
- **A failed events-file write now shows on the run.** When a workspace
  run could not write its `<label>_events.npz` (a full disk, a locked file),
  the run was marked done with a plain tick and the failure appeared only on
  a progress line the next job replaced. It is now kept as a warning: the
  job's result line and the run's final line say "events file not written"
  with the reason. The clusters and plots it did write still count.
- **The Stain Index window's Export button tip** said it saves a CSV; it
  saves the plot (PNG, PDF, SVG or TIFF), and now says so.
- **`environment.yml` matches `requirements.txt` again.** It pinned an old
  tkinterdnd2 (0.4.3, not 0.6.4), left out openpyxl, and left ruff and pyright
  unpinned while CI pins them. FlowUtils, PhenoGraph and tkinterdnd2 are not
  on conda-forge, so they now come from PyPI through the file's pip list. A
  test fails whenever the conda file and the pins drift apart again.
- **Importing OpenFlo no longer hides your FutureWarnings or exits.**
  `import openflo.pipeline` (and so `import openflo`) switched off every
  FutureWarning in the importing program, and `import
  openflo.inspect_fcs` without a file argument ended Python. The OpenFlo
  commands and the app still keep dependency FutureWarnings off the
  console, from their own startup; `openflo.inspect_fcs` gains `main(argv)`.
  No analysis numbers change.
- **Every place OpenFlo shows its version shows the same one.** Help >
  Run diagnostics, the About window, the status bar, figure stamps, methods
  text, the CLI run manifest and the audit-trail export and signed record
  each read the version their own way; in a source checkout installed with
  `pip install -e`, that could be an older version than the one saved
  sessions and export stamps record. They now all report the running
  version. No analysis numbers change.
- **Pipeline Workspace > Batch folder… says why a file failed.** The batch
  counted failures ("2 ok, 1 failed") but threw each error away. The status
  line now names the first few failed files with their reason, and every
  failure is written to the log.
- **Every Export CSV in the app follows the CSV style preference.** With
  Preferences > CSV style set to this computer's separator and decimal mark,
  only the Statistics and Frequency exports used it; the other Export CSV
  buttons (Compare, Kinetics, Plate, Saturation, Spreading matrix,
  Proliferation, Trajectory, Annotation, Audit log, Sample QC and others)
  still wrote commas and decimal points. They now all follow it. The default
  style writes the same files as before. Files OpenFlo reads back (bead log,
  panel signatures, gate tables, compensation matrices) and command-line and
  library outputs stay comma and decimal point. The audit trail CSV no
  longer gets a blank line between entries in Excel on Windows.
- **`FlowSample.export_stats` writes the percent-positive columns.** The
  library's per-cluster stats CSV lacked the `pct_pos_<marker>` column that
  `openflo-run` writes for each threshold gate, so the same sample gave
  different columns from Python and from the command line. Both now write
  the same table (`FlowSample.cluster_stats`). Existing columns and numbers
  are unchanged.
- **Library statistics no longer depend on the app's Preferences.**
  `gating.population_stats` read the GeoMean and rCV forms from the
  Preferences file when given none, so one script could give different
  numbers on two computers. It now uses FlowJo's forms unless passed
  `stat_forms`; the app passes Preferences > Statistics in itself, so the
  Statistics window, exports and layouts are unchanged. Behaviour change
  for scripts on a machine whose Preferences pick a non-FlowJo form.
- **A layout bar chart of All events shows the statistic it names.** A
  GeoMean bar on the ungated sample showed the plain Mean. Every bar now
  takes its number from the same statistics as the Statistics window, in
  the GeoMean form Preferences > Statistics picks (FlowJo's by default).
- **Edit > Add singlet gate draws the same gate as the auto-gate.** It
  fitted its band on FSC-H/FSC-A while the auto-gate, Re-place on each
  sample and the doublet filter use FSC-A/FSC-H; on widely spread singlets
  the flipped band let far more doublets through. New menu-made singlet
  gates change; gates already saved keep their corners. Behaviour change.
- **The command line finds FSC and SSC channels the way the app does.**
  The scatter-channel lookup was written three times; the command line's
  copy matched '-A' anywhere in a name, so on unusual names its FSC vs SSC
  plots could use a different channel than the cleaning steps. One lookup
  now serves all of them; standard names (FSC-A, SSC-A) pick as before.
- **FMO thresholds from the command line skip infinite values, as the
  app's FMO dialog does.** One infinite event in an FMO control made the
  command-line threshold NaN, so nothing could pass it; infinite values
  are now left out, and a control with no finite values is skipped with a
  note instead of stopping the run. Finite data gives the same threshold
  as before. Behaviour change.
- **The Python API pairs channels across samples as the command line
  does.** `align_fluor_labels`, `concatenate_by_label` and
  `common_fluor_warning` matched only identical label strings, so 'CD3' and
  'cd-3', or 'CD901b FL1' and 'CD901b', stayed apart, an unlabelled channel
  never paired with its detector's label elsewhere, and a label on -A
  pooled with the same label on -H. They now use the shared clustering's
  matcher: one set of rules for both. The loaded-samples panel warning
  follows them. Behaviour change.
- **Marker expression significance brackets sit above the cells.** They
  were placed by the per-sample medians, so they cut through the violins of
  per-cell values. They now sit above the highest plotted cell, as in the
  Frequencies window. Stars and pairs are unchanged.

## [2.8.0] - 2026-10-22

Still a public beta. Everything since 2.7.0: macOS fixes, debarcoding, mass
cytometry basics, panel check, defaults that match between the app, the
command line and the Python API, more of a session kept on reopen, and the
fixes from a comparison with FlowJo on public datasets.

### Added
- **Spectral QC is on the Tools menu.** It used to open only straight after
  a spectral unmix, so the report a reopened session brings back was
  reachable only through Panel check. Before any unmix the entry says to
  run Spectral unmix first.
- **Debarcoding.** Tools > Debarcode… splits a pooled, barcoded sample
  (fluorescent cell barcoding or mass-tag barcoding) back into its samples
  from a key CSV, by single-cell debarcoding (Zunder et al., 2015): each
  sample becomes a population, with an Unassigned one for the rest, kept in
  the session and listed in Statistics. The separation cutoff (0.3 by
  default) has a preview of each sample's yield and how it falls as the
  cutoff rises; Save each as FCS… writes one file per sample.
- **Mass cytometry basics.** Tools > Mass cytometry > Bead normalization…
  corrects signal drift over a run with the spiked-in beads (Finck et al.,
  2013), with a before-and-after plot and an Undo that also works after
  reopening a session. Gaussian parameter clean-up… removes events far out
  on Event_length, Center, Offset, Width or Residual, recomputed for each
  sample (Bagwell et al., 2020).
- **Panel check.** Tools > Panel check… predicts the similarity matrix,
  complexity index and (on conventional instruments) spillover of a planned
  panel before any data exist, from spectra you load, from the last spectral
  unmix's controls, or from an approximate built-in model on three generic
  instruments. It uses the same scores as Spectral QC.
- **PhenoGraph resolution.** The Cluster dialog's resolution box now
  applies to PhenoGraph too (as does `--resolution` on the command line).
  1.0, the default, gives exactly the same clusters as before; lower it to
  about 0.3 to 0.5 when PhenoGraph over-splits data with few markers. It
  needs the default reproducible route; PhenoGraph's Louvain has no
  resolution. The Methods text now states k and the resolution used.

### Changed
- **FlowSOM defaults to 20 metaclusters everywhere.** `openflo-run`, the
  Python API (`run_flowsom`, `cluster_jointly`) and the Pipeline panel now
  match the Cluster dialog's 20 (they used 10). Scripts that relied on the
  old default should pass `--n-metaclusters 10`; saved Pipeline settings
  that name a count keep it. CytoNorm's own metacluster count stays 10.
- **Robust SDs use the exact MAD constant.** Every place that turns a
  median absolute deviation into an SD (rSD and rCV in their MAD form,
  bead and voltage robust SDs, ratio and outlier bands, the mass
  cytometry Gaussian clean-up) now multiplies by
  1 / Phi^-1(3/4) = 1.4826022... instead of the rounded 1.4826, so those
  values rise by about 1.5 in a million. FlowJo's rSD is the percentile
  form, which is unchanged and still the default.
- **`openflo-run` no longer runs acquisition QC unless you pass `--qc`.**
  It removed drift, flow-rate and off-scale (margin) events from every file
  before gating, with no way to turn it off, while the app loads without QC
  by default (Preferences) and FlowJo has no such step. This applies to the
  analysis run, the `--batch-correct` fit and `--unmix`. In the Python API,
  `FlowExperiment.run_all` now defaults to `qc=False`. Counts and
  percentages change for files QC used to trim; add `--qc` (or
  `run_all(qc=True)`) to get the old numbers.
- **FMO thresholds default to the 99th percentile everywhere.** The app's
  FMO dialog used 99; `openflo-run --fmo-percentile` and
  `FMOGater.compute` used 99.5. Gates sit a little lower, so % positive
  rises slightly. Pass `--fmo-percentile 99.5` or `compute(percentile=99.5)`
  for the old cut. docs/algorithms.md no longer credits a paper for 99.5.
- **`compare_groups`, `compare_all_features` and `differential_test`
  default to Welch's t-test** (ANOVA for more than two groups), as the app
  and `openflo-run` do; they ran Mann-Whitney / Kruskal-Wallis, which at
  3 samples a group can't give p below 0.1. `transform` stays None, since
  bare values don't say what they are: pass `'logit'` for percentages,
  `'log1p'` or `'asinh'` for counts or intensities to match the app. Pass
  `parametric=False` for the rank tests.
- **CytoNorm fits on at most 20,000 events per batch on every surface.**
  `CytoNorm.fit` had no cap (new `max_events_per_batch`, 20,000; 0 or None
  for all), and `openflo-run --batch-correct` capped each sample at 20,000
  with its own draw; it now fits through the same function and seeded
  per-batch draw as the app's Normalize batches, so the same files give the
  same model. Pass `max_events_per_batch=None` for the old uncapped API fit.
- **`FlowSample.run_leiden` and `run_louvain` use 30 neighbours, not 15**,
  as the app, the CLI and `cluster_jointly` already did, so a script now
  gets the app's clusters. The self-test's Leiden count moves from 18 to 13
  (against 6 planted populations). Pass `n_neighbors=15` for the old result.
- **Clustering and embedding use one channel per marker by default.** A
  marker recorded as -A, -H and -W counted about three times in every
  neighbour distance. `channels=None` in `cluster`, `run_leiden`,
  `run_louvain`, `run_flowsom` and every embedding, the CLI, the Pipeline
  panel and the Cluster dialog's ticks now take each detector's -A, its -H
  only when it has no -A (a file with FL1-A and FL2-H used to lose FL2 in
  the Pipeline panel and the CLI's batch correction), and never its -W. The
  dialog still lists every channel. Pass `channels=sample.fluor_channels`,
  or tick every channel, for the old result.
- **The Cluster dialog passes "Events / sample" to FlowSOM**, which always
  trained on up to 50,000 events whatever the cap; and with no cap its
  status line says Leiden partitions up to 200,000 and FlowSOM trains on up
  to 50,000 events per sample, instead of "full data".
- **Spectral unmixing: "Non-negative abundances" is off by default** in the
  app (it was on), as it already was for `openflo-run --unmix-nonneg` and
  `spectral.unmix`. Clipping at 0 hides over-unmixing and shifts the medians
  of dim populations; the percent positive above 0 does not change. Tick the
  box for the old behaviour.
- **Annotate populations: reference matching has its own State threshold,
  3** (was the MEM threshold, 2, floored at 2), the default of
  `annotate.population_states`. A marker scoring between 2 and 3 no longer
  decides a name, and a threshold below 2 is now used as given. The MEM
  threshold (2) still sets what the labels list. Set State threshold to 2
  for the old names.
- **`openflo-run` writes its PNGs at 300 dpi** (was 150), the Preferences
  default; the new `--dpi` changes it (`--dpi 150` for the old files). The
  CLI does not read your Preferences file. The HTML report's embedded
  figures stay at 150.
- **A new layout in the layout editor starts at your Preferences dpi**
  (was always 300). Saved layouts keep their own.
- **Generate synthetic dataset: event counts start from each generator's
  own default** (20,000 per sample, 6,000 per spectral control, 12,000
  beads; were 5,000 and 8,000), so "Everything (full)" writes what
  `openflo-synth` writes. Type a smaller number for a quicker set.

### Fixed
- **`openflo-compare` counts FlowJo's AND, OR and NOT populations.** It
  walked only plain populations, so a boolean population and everything
  gated under it were left out of the report without a word (6 of 20
  populations per sample in a public FlowJo 10 workspace). They are now
  read as the workspace import reads them and counted; on that workspace
  every one equals FlowKit's count. An operand the workspace does not have
  gives a row with no count and says which. The CSV, the HTML report and
  the Compare window gain a Path column (`Lymphs/Single Cells/X`), so
  populations of one name under different parents are told apart.
- **A spillover CSV saved by numpy keeps its first channel.** numpy writes
  the header as `# FL1-A,FL2-A,...`; the `#` stayed on the first channel's
  name, which then matched no channel, and that channel was left out of
  compensation without a word (on a public matrix file, values up to
  4,086 off). The `#` is now dropped. An events CSV with such a header now
  takes its column names from it instead of naming them Ch1, Ch2, ...
- **Index-sort wells split over numbered keywords.** BD sorters write a long
  list of well positions as `INDEX SORTING LOCATIONS_1` to `_16`; OpenFlo
  read only the unnumbered keyword and found no positions (0 of 384 on a
  public file). The parts are now joined in numeric order.
- **Gating-ML export of a NOT over several gates.** OpenFlo's NOT keeps the
  events in none of its operands; the file said NOT of the first operand
  only, so another tool counted more (473 where OpenFlo counts 251). It is
  now written as an AND of every operand used as its complement, the same
  population.
- **Gating-ML export no longer names a gate it left out.** A boolean whose
  operand was not written (a cluster gate, say) still named it, and other
  tools refused the whole file. Such a boolean, and every gate under it, is
  now left out with a warning.
- **Gating-ML gates named by a fluorochrome are read on its detector.** A
  gate on a matrix in the file may name the matrix's fluorochrome instead
  of the detector; it found no channel and counted nothing. It is now put
  on the detector the matrix pairs it with (13 of 13 such public test gates
  exact). Gates inside an element other than `<Gating-ML>` itself are not
  read, as before, but the import now says so instead of reading 0 gates
  without a word.
- **FlowJo workspaces OpenFlo exports open in other tools.** FlowKit refused
  them: the file said `flowJoVersion="OpenFlo-export-1.0"`, had no
  `<Transformations>`, and named a boolean's operands `../X` where
  FlowJo 10 writes the path from the sample. Exports now follow FlowJo's
  own files in all three (the OpenFlo version moves to its own
  `openfloVersion` attribute), and declare a linear axis for each gated
  scatter parameter and for each polygon's parameters, so FlowJo draws
  polygon edges straight in data units, as OpenFlo counts them. On a public
  workspace re-exported by OpenFlo, FlowKit's counts now equal OpenFlo's for
  all 60 populations. OpenFlo reads its own exports, old and new, exactly
  as written. A polygon that reaches below 0 on such an axis is opened by
  FlowJo there; the export's warnings say so.
- **An FCS file whose HEADER and TEXT disagree on where the data ends** got a
  note saying they disagree on where it starts. It now names the end.
- **GeoMean of samples imported from a FlowJo workspace uses the
  workspace's axis.** FlowJo's GeoMean (the default form) is the mean on
  the channel's display axis, converted back, so it depends on that axis.
  OpenFlo took it on its own logicle (W=0.5, M=4.5) even when the workspace
  declared another axis per channel, so on public data a population's
  GeoMean read up to 39% below FlowJo's (252 where FlowJo's axis gives
  413), most for dim channels. A workspace import, and a `.wsp`
  template, now keep each sample's declared axes (logicle, biex, log,
  arcsinh), and GeoMean is taken on them; on that public sample it now
  equals FlowKit's to the third decimal. Sessions save the axes, so a
  reopened sample keeps them; older sessions open as before. Channels the
  workspace declares linear or not at all, and samples not from a
  workspace, are unchanged, as is how plots are drawn. The GeoMean heading
  in the Statistics window, its CSV and Excel exports and the layout
  editor's tables and bar charts names a workspace axis when one was used
  (`GeoMean FL1-A (linear, FlowJo axis: logicle W=1 M=4.42)`); with
  OpenFlo's display axis it stays `GeoMean FL1-A (linear)`, and a column
  whose samples used different axes says so. Preferences > Statistics
  explains it.
- **FlowJo polygon gates on logicle, biex, log or arcsinh axes.** FlowJo
  draws a polygon's edges straight on the plot's axes, the ones each sample
  declares in the workspace; OpenFlo drew them straight in data units, so
  an imported polygon enclosed another region. On public FlowJo 10
  workspaces 6 to 114 events per polygon differed from FlowKit; now none
  do. This applies to `openflo-compare`, the editor's workspace import and
  `.wsp` templates. A polygon put on another scale (the editor's display
  scale, or an export back to FlowJo) is traced along FlowJo's axes, within
  0.2% of the exact count in the tests. Axes the workspace does not declare,
  as in OpenFlo's own exports, keep straight edges in data units, so an
  export reads back as written. Gating-ML files already did this.
- **FlowJo Time gates use the seconds per tick FlowJo wrote.** FlowJo 10.6
  and 10.8 convert Time with ($ETIM − $BTIM) / last tick and record that as
  the gain of the Time axis, which can differ from the file's `$TIMESTEP`
  (0.0100853 against 0.01). OpenFlo now uses that gain when a workspace
  gives one other than 1, and FlowJo's Time counts on public data now
  match exactly. Without a gain, the file's `$TIMESTEP` still applies, as
  measured in FlowJo 10.10.2.
- **FlowJo 9 workspaces get a plain message.** Their `<!DOCTYPE Workspace>`
  line was refused as a "possible entity-expansion attack". OpenFlo now
  says FlowJo 9 (and older) workspaces are not supported yet and to re-save
  the file in FlowJo 10. A DTD that declares entities is still refused.
- **A workspace sample matched to the wrong file is reported.** A
  workspace can name several files alike, and the file found may not be
  the one FlowJo gated. When its event count differs from the count the
  workspace records, `openflo-compare` says so in each row of that sample,
  and the editor's import says so in its load notes. The import still goes
  ahead.
- **Batch normalization (CytoNorm) is kept when a session is reopened.**
  Applied to the loaded samples, it was lost on reopen for samples that were
  not compensated: they came back on their raw values, so gates and
  statistics silently changed. The normalized values are now saved with the
  session (Save, Save As and the autosave). After a reopen, Undo batch
  normalization says there is nothing to undo (the values from before are
  not kept); reload the FCS files to start again from the raw values. If
  the saved values are missing, the load notes say the normalization was
  not restored.
- **More of a session survives a reopen.** Samples reopened from their
  saved data kept no FCS keywords, value ranges or QC count, so
  compensation's "Apply to: this batch", CytoNorm keyword batches and
  kinetics time units saw nothing; they are now read back from the FCS
  file. Saved channel labels no longer give way to the first sample's own,
  a renamed duplicate sample (e.g. "tube [Day 9]") keeps its name and
  colour, and the cell-cycle and FlowSOM results reopen with their columns,
  so their windows no longer ask for a re-run.
- **"Display + data" downsampling is kept exactly on reopen.** A trimmed
  sample came back with all its events when the smallest sample had been
  removed or unticked. The trim is now saved and replayed, giving the same
  events. Turning the trim off after a reopen gives every event back, or
  the status line says why a sample stays trimmed.
- **A spectral unmix is kept on reopen.** The unmixed channels came back
  but the reference spectra and Spectral QC report did not, so Panel
  check's "Use last unmix" was greyed out. They are now saved with the
  session.
- **Relinking missing files picks the right one.** When two missing samples
  shared a file name (e.g. "tube.fcs" from Day 6 and Day 9), both were
  linked to the first such file found, so one sample's data loaded under
  the other's name and gates. Each now takes the file in its own folder.
- **The Methods paragraph counts each sample's events once.** Every reopen
  of a session added its samples' events again (900 events read as 1,800,
  then 2,700).
- **`openflo-run --cytonorm-mode controls` without `--cytonorm-control`
  stops with an error** instead of silently pooling every sample (goal mode
  under another name), and a batch with no sample matching the token is an
  error too, as in the app. The help now says the app defaults to
  'controls' with the token 'ref', and the CLI to 'goal' because it can't
  guess which sample is the reference.
- **The Cluster dialog embeds on the markers it clustered.** UMAP, t-SNE
  and the others ran on every fluorescence channel even when you picked a
  few. Compare embeddings also embeds one channel per marker, now with seed
  42 (was 0) and UMAP at 30 neighbours / min_dist 0.3 as elsewhere; t-SNE
  and PHATE keep their own settings.
- **The Pipeline panel says when its event cap subsampled a run**
  ("clustered 5,000 of 48,000 events"): the cap applies to the run unit's
  combined events, so a rare population can thin out.
- **macOS: UMAP, TriMap and PaCMAP no longer crash the app** when two of
  them run at once (say the warm-up and a plot). numba's only thread pool on
  macOS aborts the process when used from two threads; those calls now take
  turns there. Linux and Windows, whose pools are thread-safe, are
  unchanged.
- **macOS: right-click menus open.** Tk on a Mac reports the right button
  as button 2, so the menus on the tab strip, both trees and the layout
  editor never appeared; they now listen for the right button on every
  system, and the middle-button drag in the layout editor follows suit.
- **Gating-ML boolean gates with a NOT on one part import.** A gate such
  as "A and not B" from another program was left out with a warning; each
  complemented part now becomes an OpenFlo "not" gate beside it ("not B"),
  and the gate counts the same events FlowKit does.

## [2.7.0] - 2026-10-21

This is **2.7.0**, still a public beta (marked so on PyPI), released
under a final version number so a plain `pip install openflo` gets it and the
update check offers it to everyone on 2.6.x. The same code was on PyPI as
2.7.0b2 (pre-release, `--pre` only); 2.7.0b1 went only to the public source
mirror.

### Changed
- **No error disappears unseen any more.** An error in a background
  thread, or in background work with no handler of its own, now opens the
  same "Something went wrong" window and problem report as any other,
  instead of only printing or only flashing in the status bar. The 418
  places that caught every error and did nothing now catch only what they
  expect, write a "[handled]" line to the log, or say why nothing can
  matter there; a test keeps new ones out.
- **Dialogs say which setting is wrong.** Fifteen number settings
  (Cluster, Cell cycle, Proliferation, Bead tracking, Auto-gate, Batch-norm,
  Calibration, Embedding, MEM annotation, FMO, Spectral unmixing,
  Trajectory, Figure layout and the layout editor's text size) refuse text
  that is not a number in range with a message naming the setting.
  **Behaviour change:** several used to swap a mistyped value for a default
  without saying so, or clamp it into range; they now stop instead.
- **Re-fit per sample finds the valley before a bright population at the
  top of the range.** It used to say "one population, no valley" and keep
  the old cut when a tight population sat at the top of the data.
  **Behaviour change:** such gates now move to the valley.
- **The layout editor's Layout and Export buttons** no longer show the menu
  arrow twice.
- **The embedding warm-up no longer stalls.** Tk clean-up that a background
  thread's garbage collection triggers is handed to the window's event loop
  rather than waiting on it.
- **Group comparisons can come out significant at 3 to 5 samples a
  group.** Mann-Whitney's smallest possible p at 3 vs 3 is 0.1, so two
  groups that did not overlap at all read "not significant". Frequencies
  and Marker expression now default to Welch's t-test (ANOVA for more
  groups) on transformed values: percentages as log odds, counts as log,
  intensities on the arcsinh scale (cofactor 150). The Test box keeps the
  rank test and a t-test on raw values. **Behaviour change:** p-values in
  those windows, Compare all, and the CLI's `compare_*.csv` (now Welch's t
  on the logit of each sample's %) differ from earlier versions on purpose.
- **Paired by donor.** A tick in Frequencies and Marker expression matches
  samples by their name with the group taken out (D1_Stim with D1_Ctrl):
  two groups get a paired t-test (Wilcoxon signed-rank with the rank test),
  more get a repeated-measures ANOVA (Friedman). Differential abundance
  then models the donor as a term (`count ~ donor + group`, as diffcyt's
  edgeR model), so a donor's own level is taken out before the groups are
  compared. A sample with no partner is left out and named.
- **Saying when a test can't reach 0.05.** Every result carries the
  smallest p its test could give at those group sizes; the summaries,
  Compare all and Group comparison say plainly when that is above 0.05.
- **MESF calibration fits log-log by default.** Tools > Calibration fits
  log MESF against log MFI, the standard for bead sets spanning decades;
  Linear is one click away. `fit_mesf_calibration` and `apply_calibration`
  take `model='loglog'` and keep linear as their default.
- **Faster `openflo-run` batches, same files.** With `--workers` above 1,
  each sample's scatter plots and stats CSV are drawn in the worker that
  clustered it, instead of one at a time in the main process while the
  workers wait; group UMAPs are drawn in parallel; and `compare` takes
  `--workers` (default up to 4) and compares samples in parallel, reporting
  them in workspace order. The files are byte-identical to a one-worker run.
- **Every dialog behaves the same way.** Each window opened from the editor
  stays in front of it (no taskbar entry of its own), Escape closes it, and
  Return runs its main action, which sits beside Cancel or Close at the
  right of the button row. The layout editor and a popped-out workspace stay
  separate windows.
- **Errors in plain words.** An error says what failed and why ("The file
  may be open in another program") instead of the exception's name; Show
  details has the technical description and Copy details copies it for a
  bug report. An unexpected error opens that window once instead of popping
  the log and console open.
- **Keyboard shortcuts and About are proper windows**: shortcuts in two
  columns by menu, and About with the version, licence, how to cite (with a
  Copy citation button) and links.
- **Clearer wording.** Side-panel buttons say what they do (Delete gate,
  Delete all, Copy gates…, Populations…, Undo, Redo, Fit, Apply to all
  shown), beta tags moved into the tips, no arrows used as words (File >
  Export FlowJo workspace…), sentence case, American spelling, the methods'
  published names (PhenoGraph, t-SNE, TriMap), and the Pipeline's fields
  named in full (Method, Neighbors, Resolution, Max events, Seed).
- **The title names the session**: "session name — OpenFlo", with * while
  there are unsaved changes.
- **Menus regrouped, with their shortcuts.** Tools is in four groups
  (compensation and scales, figures, utilities, templates); exports moved
  to File, and Methods & provenance sits beside History / audit in Analyze.
  Menus show Ctrl+Z, Ctrl+Y, Ctrl+F, the zoom keys and F5, and on macOS
  the same keys answer to Command. F1 opens the documentation, and the main
  window's File menu ends in Quit OpenFlo (Ctrl+Q).
- **No pop-up after an export.** The status bar says what was saved, with
  an Open folder button, instead of a box to click away.
- **Theme: windows and plot background, chosen separately.** View > Theme
  is Light or Dark windows, and View > Plot background is White or Black;
  figures in analysis windows follow the plot background, so "Dark figures
  in pop-ups" is gone. Sessions keep their theme.
- **Readable fonts and colours.** Windows use named fonts that follow the
  window-width scaling and are never below 9 pt. Error, warning and success
  text, the drag highlight and the log pane take their colours from the
  theme, each readable at 4.5:1 or more; the log is light in the light
  theme.
- **Cluster dialog**: only the picked method's settings show (FlowSOM's
  grid and metaclusters, Leiden's resolution), and markers are listed as
  "marker (channel)", as the axis menus show them.
- **Layout editor**: Ctrl+Z and Ctrl+Y undo and redo, Ctrl+S saves the
  session (which carries the layout), and a change marks the session
  unsaved, so closing asks to save it. The empty-page hint names the real
  buttons and the status line wraps instead of running off the window.
- **Tools > Quick figure grid** is the old Figure layout, one name in the
  menu and the window, so it is not mistaken for the layout editor.

### Added
- **Results record the OpenFlo version that made them (session schema
  v3).** A gate placed by Re-place on each sample or by Auto-gate, and each
  column written by clustering, an embedding, cell cycle, calibration or
  pseudotime, carries a stamp: the step, the OpenFlo version and what it ran
  on. The `.flowsession` gains a top-level `app_version`, and each sample
  entry an `app_version` and `result_stamps` (gate stamps travel on the gate
  as `stamp`). Saving writes an older result's stamp back unchanged, so a
  later fix can find the results made before it. Each audit-trail entry
  also records the version (`version`). Version-2 sessions upgrade on open,
  their results' versions unknown; a session saved now does not open in an
  older OpenFlo.
- **Fixes reach saved sessions, once and only when you say so.** When a
  session opens, OpenFlo lists the saved results made by a version with a
  bug since fixed: each sample's gate or column, the version that made it,
  and its numbers before and after (events and % of parent for a gate).
  Tick the ones to correct and Apply (one undo step); nothing changes
  otherwise. A corrected result is recomputed with this version, its stamp
  moves to it, and its original stays in the session (a gate's
  `original`, a column's values under `<column> [original <version>]`,
  out of plots and statistics). Fixes not taken are recorded and not
  offered again; Tools > Review fixes for this session… lists them all.
  Gates and other results built on a corrected one are offered as a
  follow-up re-run, never started by themselves; for clusters, embeddings,
  trajectory, cell cycle and calibration, Open… opens that tool on the
  sample. The same list names the files exported from a corrected sample
  before the fix (when made, by which version, whether still there), with
  Show in folder; they are not re-exported. Plot images, Gating-ML,
  FlowJo .wsp, population FCS folders and the Statistics, Frequencies,
  Kinetics, workspace-comparison and differential-abundance exports are
  recorded for it too. A changed default is
  flagged, not applied. The first fix listed is the re-fit valley fix
  (#78), for gates re-placed per sample before 2.7.0b2. Exports name the
  fixes applied. The session gains `fixes_applied` and `fixes_declined`,
  and each sample entry `result_originals`.
- **`openflo-run check-sessions <folder>`** lists, for every `.flowsession`
  under a folder, the fixes that would apply to it. It only reads.
- **A gate moved by hand is yours.** Dragging, typing coordinates, the
  arrow keys or a slider takes the step's stamp off the gate (its stamp
  records the geometry it was placed with), and a pasted or copied gate
  carries none, so a later fix never overwrites a hand edit.
- **A reopened session shows its gate counts and statistics at once.** Each
  sample entry saves the counts its gates had and the Statistics window's
  last few tables (`saved_stats`, numbers only), and a reopen uses them
  instead of computing them again, but only when the sample's data digest,
  the gates (and their ancestors), the statistics chosen, the Preferences
  that change a formula and the OpenFlo version are all the same; anything
  else is computed again as before. Measured on 6 samples of 500,000
  events with 10 gates each: the counts were all shown 0.8 s after the last
  sample loaded, now as each one loads; the Statistics window was ready in
  1.1 s, now 0.25 s. Plots are not saved.
- **Normalize batches dialog.** Tools > Normalize batches (CytoNorm)
  replaces the one-click batch-norm: batches by trial / day or by any FCS
  keyword ($DATE by default), the mapping learnt from a reference sample
  in every batch (named with a token such as "ref"; CytoNorm's standard
  form) or from all samples (CytoNorm 2.0), 1 to 40 metaclusters, applied
  to the loaded samples and/or written as normalized FCS copies. It shows
  each batch before and after on a channel, the per-batch medians and a
  methods sentence, which also goes into the audit trail. Compensation
  controls and set-aside samples stay out of the fit. Restore original
  values (in the dialog, or Tools > Undo batch normalization) puts the
  loaded samples back on their pre-normalization values without reloading.
- **Excel workbooks and European CSV.** Statistics has Save as Excel: the
  whole table on one sheet, then one sheet per statistic (populations
  down, samples across), and an About sheet with the OpenFlo version.
  Frequencies can save its tidy table as .xlsx, and `openflo-run --xlsx`
  collects the run's CSV tables into one workbook. Preferences > Export >
  CSV tables can follow this computer's list separator and decimal mark
  (semicolon and decimal comma across most of Europe), so Excel opens the
  CSV in columns; copied tables follow the same setting. The default CSV
  is unchanged.
- **Set a sample aside.** Right-click a sample > Set aside from
  comparisons, with a reason (failed QC, clogged, too few events). It stays
  in the session and in the Statistics table (with a Set aside column),
  is greyed with its reason in the tree, is left out of every group
  comparison (Frequencies, Expression, Group stats, normalization) and is
  listed with its reason in the methods text. A free-text note per sample
  too. Both are saved in the session (additive keys an older OpenFlo
  ignores).
- **Colour-blind-safe colours and keyboard gating.** Samples and groups
  now take the Okabe-Ito colours, which stay distinct under the common
  colour-vision deficiencies (tab10's red and green do not); View > Group
  colors switches back to the classic palette, keeping colours you picked
  by hand. The pipeline's `--palette auto` follows. The plot takes keyboard
  focus (click it, or F6 from the gate list): the arrow keys move the gate
  selected in the list, Shift for larger steps, one undo step per run of
  presses.
- **Setup without Python.** `setup.bat` and `setup.sh` no longer stop when
  no Python 3.11+ is installed (an older Python is now refused up front
  instead of failing in pip). They use a `uv` on PATH, or download a pinned
  uv release (Windows x86_64/ARM64, macOS Intel/Apple silicon, Linux
  x86_64/aarch64) into `.tools/uv`, check its SHA-256 against the hash in
  the script and refuse to continue on a mismatch, then let uv install
  Python 3.12 and create `.venv`. An interactive Windows setup also adds
  Desktop and Start-menu shortcuts. The scripts are not code-signed, so
  SmartScreen or Gatekeeper may still warn.
- **Batch normalization helpers (library).** `openflo.batch_normalize`
  wraps the existing CytoNorm model for acquisition-day batches: group
  samples by any FCS keyword (`$DATE` by default in a dialog), fit on a
  reference sample run in every batch ('controls') or on all samples
  ('goal'), apply to new frames without touching the loaded ones, a
  per-channel, per-batch median and robust-SD before/after table with a
  methods-report sentence, and normalized FCS copies (compensated linear
  values, source keywords kept, `OPENFLO_NORMALIZATION` / `OPENFLO_NORM_*`
  provenance keywords added) written to a folder. Original files are never
  modified.
- **Combination gates.** Edit > Combination gates… (also on a gate's
  right-click menu) takes 2 to 6 gates and makes every combination of
  them, all positive to all negative, as boolean populations under the
  gates' common parent, on every sample that has those gates; a negative
  means in the parent and outside the gate, and an event with no value is
  in no combination. A polyfunctionality window shows SPICE-style bars
  per combination (group means with a dot per sample), the +/- grid and
  pies of how many gates each positive event is in, and exports the
  frequency table (NA where a frequency cannot be computed). The
  combinations are ordinary gates, so they reach statistics and the
  FlowJo export.
- **Typed gate coordinates.** A gate's right-click > Edit coordinates…
  types a threshold, interval, rectangle, quadrant divider, polygon's
  vertices or ellipse's centre and shape in the axis units (intensity;
  1.5K reads as 1,500, a blank bound is open), optionally on the same gate
  in every other sample. One undo step.
- **Gates that re-fit per sample.** A threshold or interval gate, or a
  singlet or Gaussian-mixture gate from Auto-gate, can be re-placed on
  each sample's own data (right-click > Re-place on each sample…): a cut
  moves to the density valley nearest where it was drawn, and a proposal
  is fitted again by its own rule. A grid shows every sample's old and
  new placement before you accept; a sample with no landmark keeps its
  gate and says why.
- **Compare FMO thresholds.** Edit > FMO gating has a Compare
  thresholds button: every stained sample's % positive on each mapped
  channel with the cutoff at each FMO percentile you list (99 and 99.5 by
  default, i.e. 1 % and 0.5 % of FMO events above the gate), inside the
  selected parent gate, without adding a gate. Copy or export the table.
- **FMO on histograms.** Once FMO gating has mapped a channel to its FMO
  control, a histogram of that channel draws the FMO in grey behind the
  sample, and the legend gives each one's % at or above the channel's
  threshold gate. View > FMO on histograms turns it off. The mapping is
  saved with the session.
- **Gating strategy page.** The layout editor's ＋ Strategy (also on the
  page menu) adds a page with one plot per gating step, each the parent
  population on the gate's axes with its gates drawn; with a gate selected
  in the main window, only the steps down to it. Batch export draws it for
  every sample.
- **PowerPoint export.** The layout editor exports a page, or every
  sample's pages in a batch, as a .pptx deck: one slide per page, the page
  drawn at the export resolution and filling a slide of the page's size.
- **Compare with saved session.** File > Compare with saved session counts
  every population with this session's gates and with a saved session's
  gates, on the events loaded now, and highlights each count that moved
  and each gate that changed.
- **Gate list.** File > Export gate list (CSV) writes every sample's gates
  with their population path, kind, channels and coordinates, both as
  stored and in linear units.
- **FlowJo export checks Time gates.** A Time gate whose upper edge ends
  within the first `$TIMESTEP` fraction of the run (where an edge already
  converted to seconds lands) now warns, with the events it cuts, since
  OpenFlo keeps Time in ticks and converts it to seconds for FlowJo.
- **Derived channels.** Tools > Derived channels makes a channel computed
  per event from others, such as the ratio of two detectors for a ratio
  dye, FRET, or one marker over another: `[FL1-A] / [FL2-A]`,
  `log10([FL1-A] / [FL2-A])`. Channels go in square brackets (a marker name
  works too); + - * / ** and log, log10, log2, sqrt, exp, abs, asinh, min
  and max can be used, and nothing else is run. It is computed on
  compensated linear values, shows as `D:<name>` to plot, gate and
  summarise, is saved with its formula (in the sample entry, so older
  sessions open as before) and recomputed when a session reopens from the
  FCS files. An event with no finite result (0 / 0) is NaN, not 0.
- **Kinetics.** Analyze > Kinetics follows a channel over acquisition time
  (calcium flux, dye uptake): one binned median (or mean) trace per sample,
  overlaid, and a table of each sample's baseline, peak after the
  stimulus, time to peak, area over the baseline and peak / baseline, with
  CSV and figure export. Time is in seconds when the file gives
  `$TIMESTEP`, else in ticks, and the window says which. What can't be
  computed (no baseline events, a baseline at 0 for the fold) reads NA.
- **Two windows can't overwrite one session silently.** Opening or saving a
  session by name writes a small lock file beside it
  (`name.flowsession.lock`) naming the computer and user. A second person,
  or a window of another OpenFlo, is told the session is open and picks
  Open read-only (Save then asks for a new name), Open anyway or Cancel. A
  lock left by a crash on this computer is taken over without asking.
  Before Save, or Save and close, writes over the file this window opened,
  it checks the file is still the one it read or last saved; if someone
  saved in between (or the file was deleted), it asks: Save as a copy,
  Overwrite or Cancel. Synced folders copy lock files late, so this check
  is what protects the data.
- **Every test proven to pass and to fail.** `scripts/prove_tests.py` runs
  each test on the real code, then breaks the code it guards one change at
  a time and records the break that made it fail. `docs/test-assurance/`
  holds the result for all 3,420 tests (3,406 proven both ways) and the
  method. Tests that needed a developer's own sample files now generate
  their data, and tests that could never fail were strengthened.
- Hover help on the auto-gate method choices, the embedding method boxes and
  the axis-settings parameter box.
- **Offline user guide.** Help > User guide (F1) opens a guide and
  tutorial that ship with OpenFlo, so it works without a connection: ten
  topics from a first analysis to troubleshooting, with search, and the
  tutorial can load the example dataset. Help > Online documentation still
  opens the web page. A test checks that every menu path the guide names
  exists.
- **Dean-Jett-Fox cell cycle.** Analyze > Cell cycle fits G1 and G2/M peaks
  and a polynomial S phase (Fox 1980) by default and reports their areas,
  so S-phase cells under the peaks count as S (synthetic truth 56/30/14
  read 55.8/30.5/13.6, against 53.4/29.3/17.4 by boundaries). The window
  draws the fit and lists the boundaries result beside it; Boundaries stays
  available, and `cell_cycle(method=...)` defaults to it.
- **Proliferation.** Analyze > Proliferation fits a dye-dilution histogram
  as generations one halving apart and reports cells per generation,
  precursor frequencies, percent divided and the division, proliferation
  and expansion indices (Roederer 2011). The undivided peak is found, or
  fixed at an unstimulated control's median. Too few cells read NA.
- **Spreading matrix for compensation.** Tools > Spreading matrix measures
  the spillover spread of conventional compensation from compensated
  single-stain controls, matched to their channels automatically; a
  channel without a control reads NA. CSV and figure export.
- **Several autofluorescence signatures.** Spectral unmix can find up to
  five autofluorescence spectra in the unstained control; each cell is
  unmixed with the one that fits it best, and a U:AF index channel says
  which. Spectral QC adds Unmixed pairs, an NxN plot of every pair of
  unmixed fluors.
- **Bead tracking.** Tools > Bead tracking keeps a Levey-Jennings log of QC
  bead runs (a CSV) and judges each run by the Westgard rules (1-3s, 2-2s,
  R-4s, 4-1s and 10x reject; 1-2s warns).
- **Index-sort data.** Index-sort locations in the FCS keywords
  (INDEX SORTING LOCATIONS, $INDEX and similar) are read, and the plate view
  shows each sorted cell in its well, coloured by a channel.
- **Group samples by keyword or table.** Edit > Group samples puts the
  samples into groups by an FCS keyword the files carry (tube, condition,
  plate, ...) or by a sample-to-condition table (CSV or tab separated: the
  sample or its file name, then its group), with a preview before Apply.
  The groups are the ones the sample tree and the group statistics use.
- **Plate view.** Analyze > Plate view shows a 96-well plate heatmap of the
  events, or a gate's count or percent of its parent, per well. The well
  comes from the well keyword or the sample's name (Plate1_B07); a sample
  without the gate reads NA, and samples without a well are listed.
- **Export populations, all samples.** File > Export populations, all
  samples (FCS) writes every sample's gated populations, a folder per
  sample.
- **Concatenate samples** from File: joins several samples with the same
  channels and scales into one new sample, each event tagged with its
  source in a `__sample__` column.
- **Downsampling the data can be undone.** Setting the downsample from
  Display + data back to Display only or Off restores every event, except
  in a sample whose data changed after the trim, which is named.
- **More statistics.** Analyze > Statistics adds %Grandparent, SD, robust
  SD (half of P84.13 to P15.87), MAD, any percentiles you type (P5, P95,
  ...) and the MFI ratio: a population's median over the same population's
  median in a reference sample you pick, such as the unstained control.
  The column ticks sit on three rows so they fit a laptop screen, and Copy
  table puts the table on the clipboard, tab separated, for Excel or Prism.
- **Editable figure text.** PDF and SVG exports keep their labels as text
  (TrueType in PDF, `<text>` in SVG), so Illustrator and Inkscape can edit
  them; Preferences can switch it off. Preferences also set the export
  resolution (150 to 1200 dpi, 300 by default) and the figure font, from the
  fonts installed. File > Copy plot to clipboard, and right-click on the
  figure in analysis windows, copy a figure as an image.
- **Saturation report.** Analyze > Saturation report lists, per sample,
  the percent of events at the top of each channel's range (`$PnR` - 1, on
  the raw detector values) and across any channel, flags channels at 1 %
  or more, and exports or copies the table. A channel whose range the file
  does not give reads NA.
- **Gating-ML 2.0 files.** File > Export Gating-ML 2.0 gates writes the
  active sample's gate tree in the ISAC standard other analysis tools read,
  with each channel's scale (logicle, hyperlog, asinh as `fasinh`, log as
  `flog`) and the sample's compensation matrix, so polygons keep their
  shape. Templates > From file… and `openflo-run --gates-from` read them;
  a polygon stays straight on the axes the file names. Gates Gating-ML
  cannot hold, or OpenFlo cannot read (quadrant gates, ratio dimensions),
  are left out with what is under them, and named.
- **FlowJo groups come across.** Opening a `.wsp` puts each sample in an
  OpenFlo group named after its FlowJo group (not 'All Samples' or
  'Compensation'), and the `.wsp` export writes OpenFlo's groups as FlowJo
  groups. A workspace whose FCS files moved finds them in the subfolders
  of its own folder or the FCS folder; two files of one name are told
  apart by their folder, never guessed.
- **`openflo-run` reproducibility.** Each run writes `run_manifest.json`
  (command, settings, software versions, gates, and inputs and outputs
  with SHA-256). `--gates-from` gates every sample on one population
  (`--gate-population`) of a GUI session, template, `.wsp` or Gating-ML
  file. `--gate-units data` takes `--gates` in intensities instead of
  logicle units. The comparison CSV gains `p` (Mann-Whitney U) and `p_adj`
  (Benjamini-Hochberg), as the GUI's differential abundance has.
- **Project archives.** File > Export project archive saves one .zip with
  the session, its saved data and every sample's FCS file, to send or move
  as one file. Open session opens it directly: it unpacks beside the zip
  and relinks the samples there. Samples whose FCS file was not found are
  listed when exporting.
- **Save session as.** Save (Ctrl+S) now writes back to the session you
  opened or last saved, and asks for a name only the first time; Save
  session as picks a new one. The window title shows the session's name.
- **Exploded view of a zoom or gate in layouts.** A layout plot whose zoom
  hides part of its data shows the whole plot with the zoomed region
  outlined, beside a magnified copy joined to it by connector lines, on the
  page and in Export page and Export batch. Edit… sets it per plot (Auto,
  Always when zoomed, Off), chooses the copy's side, and can magnify one of
  the plot's gates (its events, outline and %) instead of the zoom.

### Changed
- **Nothing written inside the installed package.** PhenoGraph's scratch
  files now go to a temporary folder per run that is removed afterwards, even
  when the run fails (they used to collect in a `.phenograph_cache` folder
  inside the package, which is read-only on a system Python). Saved gate
  templates now go to `~/.openflo/templates`; templates saved by an older
  OpenFlo inside the package still show in the Templates menu.
- **The editor window appears sooner.** It paints before matplotlib loads
  and the plot area fills in right after, so the window shows in about
  0.3 s instead of 0.7 s on a warm start (more on a cold disk).
- **`openflo-run --help` answers at once.** Help and argument errors no
  longer load the scientific stack (0.07 s instead of 0.8 s); the console
  script's entry point is now `openflo.cli_args:main`.
- **The window keeps answering while OpenFlo works.** Dragging a gate
  redraws only its outline, and its counts are made in the background
  after you let go (they used to be redone on every mouse move with gates
  applied). Zooming or changing axes no longer rebuilds the Samples & Gates
  tree. Trajectory, Marker expression, FMO gating, cell cycle, population
  export, Sample QC and compensation optimisation run in the background
  with a progress bar and Cancel; layout batch export shows how far it got
  and stops on Cancel. Results are unchanged.
- **Gate rows in the Samples & Gates tree show the population.** Each row
  reads the gate's name, its event count and its frequency of the parent
  ('Cells  2,796 · 69.9%') instead of its bounds, which were cut off at the
  panel's width. An unnamed gate is named by its channels ('FSC-A x SSC-A')
  or its cut ('FL1-A >= 1K'). The tree widens to its longest row and
  scrolls sideways. A population that cannot be computed reads NA.
- **Colouring by cluster gives each cluster its own colour**, the colour of
  its population in the tree, with a legend naming them. It used a
  continuous scale, so neighbouring clusters looked alike.
- **Groups are named after the sample's own folder** when no 'Day N' folder
  is above it: `synth/pbmc/` and `synth/compensation/` are two groups, no
  longer both "synth", and the example data is no longer ".openflo". A
  generic 'Blank Experiment with…' folder still defers to the one above it.
- **Samples are listed by name** once loading is done, not in the order
  they finished loading.
- **Gates imported from a FlowJo workspace come in ticked**, like gates
  drawn in OpenFlo. They came in unticked.
- **The Add FCS and Load CSV dialogs open in the folder last picked from,**
  else the current folder, else the home folder; never the installed
  package's own folder.
- **Plots are drawn the way flow papers draw them.** Scatter (FSC, SSC)
  and Time open on a linear axis, so the cells no longer sit squeezed into
  one corner of a log plot. Fluorescence opens on logicle, so events at or
  below zero keep their own positions near 0 instead of piling up on the
  axis. Plots open in pseudocolor, coloured with Turbo, a rainbow that is
  close to perceptually uniform (View → Density colors switches back to the
  classic rainbow or to Viridis). A channel whose scale a session already
  saved keeps it.
- **Logicle width and arcsinh cofactor can be set per axis.** The axis
  dialog (⚙ beside X and Y) offers Logicle, Arcsinh, Log and Linear, with
  logicle's width W and arcsinh's cofactor. These change only how the axis
  is drawn: gates select the same events, and the data is not
  re-transformed. The setting is saved with the session, its tabs and
  layout items.
- **Gates show their name and frequency on the plot.** Each gate is drawn
  with a solid outline and labelled with its name (when it has one) and its
  percent of the parent, one decimal. Quadrants are labelled in their outer
  corners, and a population that cannot be computed reads NA. View → Gate
  labels on plots turns the labels off.
- **One notation for axis ticks and percentages.** Every decade on an axis
  reads as a power of ten (10², 10³, not "100" next to "10³"). Linear axes
  read 50K and 100K. Frequencies in the Statistics table and the status bar
  have one decimal (93.0, not 93 or 92.96). A gate whose parent is empty
  reads NA instead of 0.00%.
- **No window hides its buttons.** Statistics, Methods & provenance,
  Absolute counts, Preferences, FCS inspector, Expression, Frequencies,
  Calibration and Voltage optimization opened at fixed sizes too small for
  their content, and the button row (or Update, or Detect peaks) was simply
  not shown. Every window now opens big enough for all its controls (on a
  scaled display too), centred on the main window and on the screen; a
  window made smaller shrinks its table or plot, not its buttons.
  Preferences scrolls when the screen is too short and lists themes by
  name; the layout editor's toolbar wraps onto two rows when narrow.
- **Statistics tells a parent from its child.** The Population column
  shows each gate's own name, indented under its parent, in a column as
  wide as the names; the exported CSV keeps the full path. Statistic
  columns are as wide as their headings.
- **Sharp text on scaled Windows displays.** OpenFlo declares itself
  DPI aware, so at 125 % or 150 % Windows no longer stretches a blurry
  96-DPI image of every window.
- **One answer to "is this engine available?".** Help → Environment,
  Compare embeddings, the Cluster dialog and the Pipeline all test an
  engine by importing it (in a separate process, once per session), so a
  package installed without its own dependencies is shown as "fails to
  load", with the reason, everywhere, instead of being offered and then
  producing nothing.
- **No stray untitled box over a window.** It was a hover tip left behind
  when its window closed, or was busy, under the pointer. Tips now close
  with their window and are not shown once the pointer has left.

### Added
- **Compensation can be applied to the whole acquisition batch.** Apply
  reached only the highlighted sample, so a set of files took one Apply
  each, and its tooltip said "every loaded sample". The Compensation window
  now has "Apply to: this sample / this batch". The batch is the samples
  acquired like the highlighted one, read from each file's keywords rather
  than its folder: the same instrument (`$CYTSN`, else `$CYT`), acquisition
  date (`$DATE`) and detector voltages (`$PnV`) on the matrix's channels,
  and the same stored spillover matrix when both files carry one. The
  window lists the batch, and hovering it says why each other sample was
  left out (other voltages, another date, no keywords). A file without
  these keywords is never guessed into a batch.
- **Tabs in the Samples & Gates tray (beta).** A tab is a saved view: its
  samples and gates, their on/off states, and the plot's axes, type,
  colouring, axis types and zoom. Selecting a tab shows and plots only its
  members and restores its plot; "All" always holds every sample. ＋ makes a
  tab from the selected rows (or empty); right-click a tab to rename,
  duplicate or delete it. In the tree's right-click menu, "Copy to tab" adds
  the selected samples or gates to a tab (a gate brings its ancestors and
  subtree), and "Apply to other tabs" (all, or chosen) pushes their on/off
  state to other tabs. "Within a tab (choose samples)…" applies it to only
  the samples you find and tick in one other tab, matching gates by
  population name. Samples and gates can also be dragged onto a tab on the
  strip: an arranged tab (samples from several groups, or its own order)
  holds them in a Presort zone at the top of its tree, which grows as needed
  and vanishes when empty; drag a row out of it to place it. Any other tab
  takes them straight to the top of its stack. Items dragged back from the
  Pipeline onto the tree or a tab join that tab. The main plot keeps your
  zoom through every redraw of the same view (a gate edit, a toggle, a tab
  switch) until Reset, and each tab keeps its own. Gates are shared: an edit shows in every tab holding
  that sample. The tabs pop out with the tray. The layout editor's "last
  displayed" view also reads the views saved in tabs.
- **Sessions save the tabs and the layout (schema v2).** `.flowsession`
  gains `view_tabs` and `layout`; version-1 sessions upgrade on open (one
  All tab, no layout). A session saved now does not open in an older
  OpenFlo.
- **Layout editor (beta).** The side panel's Layout button (was "to be
  added") opens a FlowJo-style editor of pages: plots of gated populations,
  stats tables (Count, %Parent, %Total and per-channel Median / Mean /
  GeoMean / CV / rCV), violin / box / bar charts across samples, and text
  boxes. Drag to move, drag the corner to resize, double-click to edit; an
  optional grid, and soft snapping to grid lines and to other items' edges,
  corners and centres, with guides. Samples and gates dragged from the
  Samples & Gates tree or the Pipeline (docked or popped out) land as plots,
  shown as that population was last displayed (Preferences can make it the
  current graph instead), or join the plot, table or chart they are dropped
  on, so several samples and populations overlay in one plot. A plot keeps
  the axis types and zoom it was taken with; when much of its data falls
  outside, a Zoom to fit badge offers (never applies) a refit. Cluster
  results (PhenoGraph, Leiden, FlowSOM) colour a plot by cluster and their
  populations can be plotted and tabulated. A View zoom (Fit, 50-200%,
  custom) sets the on-screen resolution; Export DPI defaults to 300 (150,
  600, 1200 or custom). Pages can be added, renamed, duplicated, items copied
  or moved between them, and pages imported from or sent to another
  project's layout file. The layout re-applies to every sample, matching
  populations by name; Batch export… writes every page per sample. The
  mouse wheel scrolls the page (Ctrl+wheel zooms it, Shift+wheel scrolls
  sideways); over the selected plot it zooms that plot around the cursor.
  Holding the middle
  button drags its view, and right-click has Center zoom here, Zoom in,
  Zoom out and Zoom to fit; the view is kept with the plot. A cross-page
  host in the left margin keeps copies of items dragged onto it, to drag
  onto any page or place on every page; each is listed by number, kind,
  populations, axes and the page it came from, and can be renamed. Drag
  the host's edge to widen it; pointing at an entry outlines the items on
  the page that are still true duplicates of it (same populations, axes,
  zoom, colours...) and marks (◆) the tabs of other pages that hold one.
  Every item has a lasting id (P1, S2, C3, T4), shown in its corner on
  screen and in the host, so look-alike plots can be told apart. The toolbar reads left to
  right: insert, edit, the sample shown, Export (its dpi on the button, 300
  by default) and the Layout menu; the row below holds the page tabs, page
  size, grid, snap and the on-screen zoom. A plot dragged
  onto a stats table or chart supplies its samples (and its populations, if
  it has none). Each layer's colour can be set per item; a default colour
  list (layer 1 red, 2 blue, ...) fills in, and an override toggle (off by
  default) makes every layer use that list. A population that cannot be
  computed reads NA in tables, gets no bar (NA instead) and no violin, and
  its plot says so; a measured empty population still reads 0. Layouts
  save to `.oflayout` files (version 2; version-1 files open). Also under
  Tools → Layout editor (beta)….

### Changed
- **Saving and reopening sessions is much faster.** A session keeps each
  analysed sample's events beside it. They were CSV text, and formatting
  every value as text was most of a save: about 10 s per 300,000-event,
  24-channel sample, holding the windows for the 5-minute autosave. They
  are now binary (`<session>_data/<sample>.npz`, every value and type kept
  exactly): four such samples save in 0.5 s instead of 44 s, reopen in
  0.6 s instead of about 6 s, and take 58 MB each instead of 136 MB.
  Sessions with CSV sidecars still open, and are converted on their next
  save. A column the binary format can't hold (a nullable or categorical
  one) keeps that sample on CSV.
- **The 5-minute autosave no longer freezes the windows.** It now writes on
  a background thread, as the close does; a close or Save started while it
  is writing waits for it.
- **The first save after opening a session no longer rewrites every
  sample.** The sidecars the session was opened from are remembered, so the
  autosave and the close copy an unchanged one instead of encoding it again.
- **Faster analysis with identical results.** Each of these gives the same
  numbers as before, bit for bit, checked against the previous code:
  - FlowSOM training (and CytoNorm, which uses it) runs compiled with numba,
    already installed with UMAP: about 14 s to 1.2 s per sample at the
    defaults.
  - The Statistics table splits large tables across CPU cores and computes
    only the statistics asked for: 31 s to 10 s for 2 million events, 20
    gates and 16 channels on 4 cores, faster with more.
  - Leiden and Louvain neighbour searches run on several cores: 7.8 s to
    2.6 s for 50,000 events on 4 cores. Ties between equally near events
    resolve exactly as before.
  - Exporting a population as FCS converts the events in one step: 9.4 s to
    1.5 s for 2 million events and 16 channels, with about 1 GB less memory,
    and a byte-identical file.
  - Integer FCS files that store fewer bits than their words hold (10-bit
    data in 16 bits, for example) load about 70x faster: 8.8 s to 0.12 s for
    2 million events and 20 channels.

### Removed
- **Out-of-date developer files.** DESIGN_NOTES.md (last checked against the
  code in July, before most of the current interface) and five one-off
  scripts nothing used: four speed benchmarks and mutate_controls.py.

### Fixed
- **The public mirror's CI no longer fails its privacy gate.** That job
  and the release build's gate step ran scripts/publish_public.py, which is
  kept out of the mirror because it holds the private token list. Both
  now skip on the mirror; the gate still runs here before every snapshot
  and every PyPI upload.
- **Compare embeddings shows Run and Cancel on a 150 % display.** The
  window took a fixed 420x360 and packed its buttons last, so larger text
  squeezed the button row to half height on Windows. It now takes the size
  its content asks for.
- **New windows stay on a busy machine's screen.** On a loaded Windows
  PC a window could be fitted on opening and then put back where Windows
  first placed it, past the bottom of a laptop screen (seen with Plate
  view at 1366x768). The editor checks the place again just after.
- **Help > Report a problem reaches the issue tracker.** It, and Help's
  documentation link, opened the private development repository, a 404 for
  everyone else. They open openflo-public now, and a test fails on any link
  to the private repository in what ships.
- **FCS files with common writer quirks open.** A file whose $ENDDATA is
  one byte off, whose HEADER and TEXT disagree on where the data starts, or
  that chains a second data set with $NEXTDATA was refused and reported as
  "cut short" or "damaged". Each now loads (the first data set, for a
  chained file) with a load warning naming the quirk; the compensation
  readers and the FCS inspector read them too. A file that is really
  damaged still fails, with a message that names the quirk when one is the
  cause.
- **Clustering and the FlowSOM tree repeat with their seed.** igraph has no
  number seed: `layout_fruchterman_reingold(seed=)` takes starting
  positions, so the tree layout was drawn differently every time. It now
  runs on a generator seeded from `seed`. Louvain left igraph on a fresh,
  unseeded generator after each run, so `random.seed()` stopped controlling
  igraph for the rest of the session; it now hands back the default.
  PhenoGraph's seeded Leiden backend stays the default, as before.
- **Leiden noise reads as noise.** Its unassigned bucket imported as
  "leiden -1" in a palette colour and the Populations menu left Leiden out;
  it is grey and named "Unassigned (noise)", and the menu lists it (other
  Leiden populations keep their names, such as "leiden 3").
- **`python -m openflo.inspect_fcs` lists the channel keywords** again
  (flowio 1.x returns them lower-case, without the `$`).
- **The update check never offers a beta to someone on a final release**,
  and without the `packaging` module a beta no longer sorts above its own
  final release.
- **The README's licence note** said OpenFlo does not import igraph and
  leidenalg (both GPL) directly; it does, and the note says so.
- **The Cluster dialog starts FlowSOM at 20 metaclusters, and says why.**
  Asked for exactly as many metaclusters as there are populations, FlowSOM
  merged a rare (1.5%) population into a neighbour (F1 0.22; 0.99 with 12).
  The dialog now starts at 20 (was 10), notes "set above the populations
  you expect" beside the field, and its hover tip explains the reason and
  how to join extra metaclusters with an OR gate. **Behaviour change:**
  FlowSOM runs from the dialog at its default now make 20 metaclusters, not
  10. The CLI and the Python API keep 10.
- **A 30-channel recovery test for every clustering method.** Eight planted
  populations in a lineage tree, one of them rare (1.5%): PhenoGraph, Leiden
  and Louvain must recover all eight (ARI >= 0.95, each population F1 >=
  0.9), FlowSOM the seven common ones, and the rare one when asked for more
  metaclusters than populations. The same checks must fail on data with no
  structure and on random labels.
- **macOS is tested on the public mirror.** A macOS job in ci.yml runs only
  on openflo-public, where GitHub's macOS runners are free (they bill at ten
  times Linux on the private repository), so each mirror refresh runs the
  suite with the GUI on macOS.
- **The PyPI release waits for the tests.** A version tag ran only the type
  check before building and publishing; it now runs the whole CI workflow
  (tests with the GUI, type check, privacy gate, install checks) first.
- **A status message stays put after the gate tree rebuilds.** On Windows,
  adding FMO gates (or an FMO refusal) could have its message replaced by the
  selected gate's count, because the tree re-selecting its own row was taken
  for a click.
- **The editor opens on Tk 9.** The drag-and-drop package pinned at 0.4.3
  stopped OpenFlo from starting on any Python that ships Tk 9 (uv's 3.14
  and 3.15 builds, python.org's macOS installer from 3.14.5). It is now
  0.6.4, and if drag-and-drop still can't load, the editor opens without it
  instead of not at all.
- **Identical groups keep p = 1 with SciPy 1.18.** SciPy 1.18 returns NaN
  for a Mann-Whitney test where every value is the same, so a cluster or
  population with the same share in both groups read NA in the comparison
  CSV, differential abundance and group statistics. It is 1 again on every
  SciPy.
- **Cluster populations of a sample reopened without its clustering read
  NA, not 0.** A session whose processed data was not found reloads that
  sample from its FCS file, without the cluster column: every cluster read
  0 events under a group holding all of them. They now read NA, and the
  load says which results were not found.
- **A session keeps its previous save.** Saving over a session keeps the
  earlier version as `name.backup.flowsession`. A session that can't be read
  says so in plain words and offers that backup, and resuming after a crash
  skips a damaged autosave for the newest one that reads.
- **Save and close updates the session you opened.** It used to write only
  the autosave, so the file you opened was left as it was at your last
  save.
- **Problems found while loading are shown.** A renamed channel, an event
  count that disagrees with the data, a spillover matrix that could not be
  used, or a workspace population that was not imported went only to the
  log or to a status line the next sample overwrote. They now appear
  together in one "Notes from loading" window and are kept in the history.
- **Damaged or unusual FCS files.** A parameter without `$PnN` is named
  `Ch<n>`; one without `$PnR` takes the range its `$PnB` allows (as FlowJo
  does); two channels with one name load as `FL1-A` and `FL1-A (2)`; and a
  cut-short or non-FCS file says so in plain words instead of showing a
  parser error.
- **Spillover keywords that name markers.** A `$SPILLOVER` listing marker
  names (`$PnS`) instead of detectors is matched to the detectors when each
  marker belongs to exactly one, instead of leaving the sample
  uncompensated. Values past the end of the matrix are reported.
- **CSV files in common layouts.** Load CSV detects semicolon, tab and bar
  separators and decimal commas, skips `#` comment lines at the top, keeps
  the first event of a file with no header row (columns `Ch1`, `Ch2`, ...),
  and refuses a file with no numeric column in plain words.
- **Undo after compensation or a transform change.** Undo can't reverse
  those, and it used to undo the gate change made before them without a
  word. It now says it can't, and the next Undo goes on to the gate change.
  Undo no longer brings back the gates of a removed sample.
- **Exported FCS files keep their keywords.** Every keyword from the source
  that does not describe the file's layout is carried over (`$SRC`, `$OP`,
  tube and well names and more; the source's `$FIL` as
  `OPENFLO_SOURCE_FIL`), and the matrix the values were compensated with is
  recorded as `OPENFLO_APPLIED_MATRIX`. Keywords about compensation are not
  carried, so no reader compensates the values twice.
- **A session sample whose FCS file is missing is no longer deleted by the
  next save.** Opening a session skipped a sample whose file had moved, and
  the save or autosave after it wrote the session without it and its gates.
  The sample is now kept offline and saved back unchanged, and after opening
  OpenFlo offers to look for the missing files in a folder (and its
  subfolders) and relinks them by file name.
- **A session's saved data cut short no longer loads part of a sample.** The
  per-sample data beside a session is written whole or not at all, and one
  that is damaged or holds fewer rows than recorded is rebuilt from the
  sample's FCS file, with a warning.
- **Log-amplified and gain-adjusted FCS files load as intensities**
  (behaviour change). Integer data with `$PnE` log amplification was read as
  raw channel numbers and `$PnG` was ignored; both are now applied on load
  and recorded in the history. A session holding such a file now reads it
  as intensities. Float data is left as stored.
- **A gate on a channel a sample lacks reads NA with the reason**
  (behaviour change). It used to admit every event, so the population read
  100%. It now admits none and Statistics, the report and the tree show NA
  ("channel X is not in this sample").
- **FlowJo AND / OR / NOT gates are imported from and written to .wsp.**
  They were dropped on import without a word, with everything under them.
  An operand that can't be found reads NA with a warning.
- **Pipeline (beta) says when an embedding can't run.** TriMap was ticked by
  default, and without the `[embed]` extra it was skipped with nothing but a
  log line: the run ended "Done: 4 ok" with no TriMap output. PHATE, TriMap
  and PaCMAP are now unticked and disabled in the panel when not installed
  (the tooltip says how to install them), and a run that asks for one anyway,
  or whose embedding fails or makes no plot, lists it in the run's summary.
- **The highlighted sample is always one on the plot.** After loading
  several files the first was plotted but the last to arrive was
  highlighted, so a gate drawn with "all shown" went to both and
  compensation went to a sample not on screen. Now the plotted sample is the
  highlighted one after a load, highlighting an unticked sample ticks it,
  clicking a ☑/☐ box no longer moves the highlight, and unticking the
  highlighted sample moves the highlight to one still plotted.
- **The Copy gates dialog shows its Copy button.** Its four buttons sat in
  one row about 560 px wide inside a 420 px dialog, so Copy, packed last,
  got no room and only appeared if you widened the window. Select all /
  Deselect all and Copy / Cancel now sit on two rows of a 460 px dialog.
- **Copying gates no longer stacks duplicates.** Copying appended every
  gate, so a sample that already held it (copied before, or drawn there with
  "all shown") got a second, identical-looking row. A gate the target
  already has is now reused; the same population drawn differently (same
  kind, axes and name, under the same parent, and only one such) takes the
  copied geometry in place, keeping its id, on/off state and children; the
  status line counts both. Anything less certain is appended as before.
- **A FlowJo export names each unnamed gate the same in every sample.**
  An unnamed gate was written under the editor's per-sample gate id, so
  the same gate could be `g2` in one sample and `g3` in the next (any
  sample that had once had a gate deleted numbered on from there). FlowJo
  matches populations across samples by name, so its tables and group gates
  didn't line up. An unnamed gate is now named for its axes (`FSC-A x
  SSC-A`, or the channel of a 1-D gate), and siblings with the same name get
  `(2)`, `(3)`. Before: 6-sample export, populations `g1`/`g2`/`g3` with
  ctrl_d1 off by one. After: `FSC-A x SSC-A` / `FL1-A x FL2-A` in all six.
- **Closing a large session no longer freezes OpenFlo.** "Save and close"
  saved on the window thread, rewriting every sample's processed-data CSV:
  about a minute for a large session, with every window marked "Not
  Responding" and no message, and each extra click on ✕ queued another full
  save. The save now runs in the background behind a "Saving session… n of
  N samples" window, extra clicks only bring that window forward, and a
  sample's CSV is rewritten only when its data changed since the last save,
  which also makes the 5-minute autosave quick when nothing changed.
- **Closing asks whether to save the session.** ✕ autosaved every time,
  and a large session (every sample's data rewritten) froze every window
  for up to a minute with no message, so the windows looked as if they
  would not close; each further ✕ queued another save. It now asks: Save
  and close, Close without saving, or Cancel. A second ✕ while closing is
  ignored. (A stop-gap: making the save itself fast is its own change.)
- **The update offer asks Update or Cancel.** It asked Yes / No / Cancel,
  and No opened the release page: three ways to say yes. The release notes
  link is now in the question's text.
- **Export to FlowJo keeps gates on a channel of unknown scale.** A column
  of an older OpenFlo CSV with no transform record has no transform to undo,
  so its gates reached FlowJo in display units with only a log line (an
  asinh cut at 4.0 became an intensity of 4.0). When the sample's raw FCS
  can be read, the channel is now matched to it rank for rank, as FlowJo
  will gate it, and the gate keeps its events (a cut exactly, a polygon to
  within its re-traced edges). Without the FCS the gate is still written,
  as stored. Either way a warning after the export names each such gate.
- **A sample on the same transform with other settings is put on the
  editor's.** A library export on asinh cofactor 5 loaded beside samples on
  the editor's asinh (cofactor 150) kept cofactor 5: the same events plotted
  at median 4.45 beside 1.16, its axis labels were wrong, and the Expression
  window pooled both scales into one violin. The parameters are now compared,
  not just the method, for the first sample too. A restored session's gates
  move with the data: a cut drawn on cofactor 5 held 380 of 800 events, and
  without converting it held none after reopening.
- **A population that cannot be computed reads NA, not 0.** A gate whose
  region is unknown (a FlowJo ellipse not converted, a boolean that lost an
  operand, an ellipse whose covariance describes no ellipse) selects
  nothing, and so does every gate under it or built on it. Statistics,
  Frequencies and its comparisons, the report and the gate's status line
  showed that as a measured 0 events. They now show NA with the reason,
  Frequencies leaves it out as missing, and the tidy CSV writes NA.
  - NOT or OR over such an ellipse now admits no events too; NOT over it
    admitted every event.
- **A FlowJo gate imported onto a channel of unknown scale reads NA.** Its
  coordinates are in FlowJo's linear units and cannot be converted to a
  channel whose display scale is unknown (an older OpenFlo CSV with no
  transform record). It was kept as is, comparing a linear cut against
  values on another scale, with only a log warning. It is now kept but
  selects nothing, and its population, everything under it and every
  boolean built on it read NA with the reason.
- **`openflo-run`'s shared clustering and comparison files.**
  - A run with one group removes an earlier two-group run's comparison
    files (`compare_<A>_vs_<B>.csv`/`.png`, `compare_shared_clusters.csv`)
    and says so, instead of leaving them as if it had made them. A file
    that cannot be removed is named and the run exits 1.
  - Channel labels match across samples despite common real spellings: a
    fluor name at either end ('CD3 FL5' on FL3-A), Greek letters
    ('CD8α' = 'CD8a') and detector names that differ only in case
    ('FL7-A' / 'fl7-a'). Such channels were dropped before.
  - Pooled and unpooled events follow one noise rule: each finite event
    takes the label of its nearest labelled pooled event, so a sample's
    "Unclustered (noise)" share no longer scales with how much of it was
    pooled. Only rows with a non-finite marker value stay noise.
  - The shared PhenoGraph's RAM check applies with the default
    `--workers 1` too; with too little free RAM it runs on one core and
    says why.
- **The compensation editor's Apply keeps what was computed on the
  sample.** Apply replaced the sample's data with a fresh load of its FCS.
  Clusters, embeddings, U: abundances and _pos flags were lost, so their
  populations selected no events and gates on them selected every event. A
  downsampled sample came back with all its events.
  - Apply now re-compensates the sample's own events in place: every event
    and column stays, and each channel keeps its transform.
  - The status line names what was computed before the change and asks
    you to re-run it.
  - A sample opened from a CSV with no record of its compensation and no
    FCS behind it is refused, with the reason. It used to fail with "could
    not parse FCS".
- **A session with Leiden or FlowSOM populations can be saved.** Saving,
  and the autosaves, failed with "Object of type int64 is not JSON
  serializable".
- **Gates that cannot be evaluated select nothing, and say so.**
  - A boolean gate over a boolean that lost an operand (or over a gate
    under one) now admits no events. With the inner boolean empty, NOT over
    it admitted every event, and OR with it was the other operand alone.
    Clear, Cut, session restore, .wsp ingest and template apply now also
    name the booleans built on a broken one.
  - An ellipse whose covariance is singular or not positive definite
    admits no events instead of every event. Exported to FlowJo it is still
    the all-pass rectangle, and the warning says FlowJo will count every
    event.
- **Open-sided gates are drawn in full on every view.** A quadrant, an
  imported max-only range, or a polygon opened at an axis end drew only part
  of its outline on a fluorescence channel's log and symlog views (no
  outline at all on symlog). An open interval bound no longer draws a line
  or stretches a linear view to ±1e12.
- **Editing overlapping polygons grabs the nearest vertex.** A click on one
  polygon's corner took the first-drawn polygon's corner ~9 px away; the
  nearest vertex (then the nearest edge) of all polygons now wins.
- **FMO gates are placed at the FMO's linear cutoff.** The FMO dialog took
  the percentile in the FMO tube's own display coordinates and used it as a
  gate value on the stained sample. An FMO on asinh cofactor 5 beside a
  stained sample on cofactor 150 called 5.36% positive where 50.52% is
  right; an FMO of unknown scale gave 0.0%.
  - The cutoff is the FMO's percentile on its linear values, mapped into the
    stained sample's display coordinates. With a parent gate selected, the
    FMO is read through it in the stained sample's coordinates.
  - An FMO or stained channel of unknown scale is refused, and the status
    names the channel, the FMO and why.
- **A logicle scale inferred from the value range is marked as a guess.**
  A column of an older OpenFlo CSV with no transform record, whose values
  all lie in the logicle range, was taken as logicle. A dim channel on asinh
  falls in that range too: Statistics reported a linear median of 1793.94
  where 80.56 is right.
  - The entry is kept as logicle but marked guessed, through re-saves,
    session restore, re-transforms and pooled Workspace runs.
  - Its statistics are titled "(linear, guessed logicle)" in the Statistics
    window and its CSV. Expression and Group comparison name the samples
    whose medians rest on a guess.
- **`marker_expression` names the samples it could not use.** A sample of
  unknown scale went into `differential_test` as NaN and was dropped
  without a word. The groups now list omitted and guessed samples, and each
  result row carries `omitted_a/b` and `guessed_a/b`.
- **Compensation-control names.** The rule took any word ending in "comp"
  ("recomp", "precomp", "Decomp_1", "Autocomp", "TComp_1") as a compensation
  control. It now names the bead brands written as one word (UltraComp,
  OneComp, VersaComp, AbC, ArC). "Non-comp" and "No-comp" are samples.

## [2.6.2] - 2026-10-09

### Changed
- **Example markers and cutoffs are generic too.** The example panel,
  synthetic data, CLI defaults, docs and tests now use the markers `CD901b`,
  `CD902` and `CD903` (they still parse as CD markers) and round example
  cutoffs (0.5 / 0.4 / 0.45). The privacy gate blocks the real markers.
- **Examples, fixtures and docs use generic detector names.** Channels in
  the example panel, synthetic data, CLI defaults, README, tests and golden
  fixtures are now `FL1-A`, `FL2-A`, ... instead of real fluorochromes, and
  the comp-control matcher tests use generic dyes (`FLB`, `FLB-Cy7`, ...)
  with the same tandem structure. The privacy gate now blocks the three
  most common real ones, except in a functional fluor catalog
  (`src/openflo/fluor_catalog.py`), which names dyes without revealing a
  panel. Note: a session or template saved against the old example channel
  names will not match the renamed example panel.
- **Repo tidy for the beta.** Removed four empty files at the repo root
  (`UMAP`, `data`, `events`, `i'`) left by stray shell redirects, and
  CONTRIBUTING.md now points to `src/openflo/pipeline.py` for
  `OpenFloError` instead of the nonexistent `flow_pipeline.py`.
- **The privacy gate now runs on every PR and before every PyPI upload.**
  It used to run only when the public mirror was refreshed, and the sdist
  is built from this repo, so nothing scrubbed what PyPI would get. That
  gap was real: the sdist shipped `scripts/publish_public.py`, whose
  pattern list names the private tokens the gate exists to block.
  MANIFEST.in now excludes it, `publish_public.py` gains `--check` and
  `--check-dist DIR`, and CI's new `privacy gate` job and the release
  workflow run them.
- **The side panel is compact, and the plot's controls fit the default
  window.** At 1500×840 the Samples & Gates panel took 747px, half the
  window, and the plot's control bar was cut off ("Color" showed one
  letter).
  - The panel is now 372px and the plot pane 1116px.
  - The action buttons use tighter padding and sit in three columns.
    Undo and Redo share one cell.
  - The Pipeline button reads "Pipeline (beta)".
  - A "Layout (to be added)" button marks the place of a FlowJo-style
    layout editor, which is not built yet. Clicking it says so and offers
    File → Figure layout…, which builds multi-panel figures from preset
    arrangements.
  - Showing the log/console no longer widens the panel.
  - The tree's "All" heading is no longer clipped.
- **Acquisition QC on load is off by default.** It is a new Preferences
  option: Loading → "Run acquisition QC on load". QC removes events from
  time bins where the signal drifts or the flow rate jumps, and events piled
  at a channel's ceiling, before any gate. FlowJo has no such step, so with
  QC on, the same gates count fewer events in OpenFlo than in FlowJo.
  - Turning the option on applies to files loaded afterwards.
  - A sample keeps the choice it was loaded with when it is re-compensated,
    reopened from a session, moved to another window or reloaded by the
    Workspace.
  - Sessions saved before this change reload their samples with QC, as they
    were loaded.
  - `openflo-run` is unchanged.
- **The type check gives the same answer locally and in CI** (development
  only; nothing a user runs changes).
  - CI and the pre-push hook now run the same `scripts/typecheck.py`, with
    the same packages: CI also installs the optional backends
    (`requirements-typecheck.txt`), which it used to leave unresolved.
  - The script refuses to run (exit 2) when pyright would read a different
    environment than CI: wrong package versions, a different pyright, or
    pyright resolving imports from another interpreter.
  - In a git worktree it uses the main checkout's `.venv`; no junction needed.
  - A release tag is built only after the same type check passes.

### Fixed
- **Reference spectra of dim dyes on autofluorescent cells.** The positive
  population of a dim single-stain control was picked by total brightness.
  It then included bright-AF cells, which mixed autofluorescence into the
  dye's spectrum. Example: a dye at 400 on cells where 30% have 10x AF read
  cosine 0.53–0.98 to its true spectrum, and unmixing error was 0.38–0.72.
  - Positives are now picked by the dye's own excess in its primary
    detector. Each event's autofluorescence is subtracted using its nearest
    unstained neighbours in the detectors where AF dominates. The same case
    now reads 0.9999 and unmixing error 0.044–0.061, which matches the
    true-spectrum floor.
  - Guardrail: the old estimate is kept unless the two estimates disagree
    (cosine < 0.99) or the control is poorly separated. Over a 576-cell
    simulation grid, no cell got worse than before. Every bright dye
    (≥10k) and every control without AF variation gives a bit-identical
    result.
  - Each spectrum now says how it was built. Controls too dim to trust are
    named with a recommendation (beads or a brighter fluor), in the CLI
    report, the editor status bar and the Spectral QC window.
  - New `method='auto'|'total'|'matched'` and `beads=` options, and the CLI
    flags `--unmix-spectra` and `--unmix-beads`.
- **Selecting a sample or gate on large files is fast.** At 20M events,
  clicking a sample row took 1.4 s and clicking a gate row 13 s. Every replot
  shuffled all events to pick the drawn subsample, re-scanned them for
  missing values, and recounted each gate's chain twice.
  - Now 0.2 s for either once a sample has been prepared. The first view of
    a sample takes 0.4 s, and 1.8 s for a gate row.
  - Filter mode went from 8.1 s to 0.18 s, Highlight from 3.0 s to 0.27 s,
    and Histogram from 1.1 s to 0.17 s.
  - After a change, the displayed sample is drawn first. The other loaded
    samples are prepared in the background, at about 1.7 s per 20M sample,
    without blocking the window.
  - No count, percentage or histogram value changes. The drawn subsample is
    still fixed per sample, axes and cap, and now also across restarts.
  - Caches are dropped whenever a sample's data or a gate on its chain
    changes, and are bounded at 192 MB.
- **Gate bounds are shown as intensities, not stored logicle values.** A cut
  at an intensity of about 1,000 read `CD3-A >= 0.453` and now reads
  `CD3-A >= 987`, in the same style as the axis ticks.
  - Applies to the gate list, unnamed population names in Statistics,
    Frequencies and their CSVs, the histogram slider, the auto-threshold
    status, the backgate legend, the Expression, FMO and Workspace windows,
    and the `openflo-run` log.
  - Open sides are said as open (`CD3-A < 2.5K`) instead of printing the
    ±1e12 sentinel. A channel of unknown scale keeps its stored value,
    marked "(stored, scale unknown)".
  - Colour bars and the CLI scatter PNGs are ticked at round intensities
    (`0, 100, 10^3, 10^4`) instead of `0.2 … 1.0`.
  - Populations are still matched across samples by gate structure, so
    Frequencies is unaffected by the new names.
- **Frequencies: a population missing from a sample is missing, not 0.**
  - Populations were matched across samples by their displayed path. An
    unnamed gate's path includes its coordinates, so a cut nudged in one
    sample, or a marker on another detector, split one population into
    several.
  - Differential abundance then counted each gap as 0 events. A gate drawn
    only in one group's samples read as a population that had vanished from
    the other group.
  - Populations now match by gate name, or by kind of gate, markers and
    position among siblings.
  - A sample that still lacks a population shows it as missing in the
    table, the tests, the overview and the exports. Differential abundance
    fits it on the samples that have it and reports `n_missing`.
  - %Parent of an empty parent is NaN, not 0%.
- **Compensation is applied once, with each sample's own matrix.** Reported
  as "either ignored or applied twice"; both happened.
  - **Applied twice.** A second compensation call (`auto_compensate` then
    `compensate_from_wsp`, the same call twice, or `FMOGater.prepare` run
    twice) compensated values that were already compensated: a channel with
    0.30 spillover moved by about 15,000 units. A new matrix now replaces the
    one applied before. Compensating a channel that is already transformed
    raises `CompensationError` instead of mixing logicle values.
  - **Wrong matrix or none.** `compensate_from_wsp` applied the workspace's
    first matrix to every file, and raised on a workspace with no matrix.
    That affected Compare workspace, `FMOGater` and `Experiment.run_all`. It
    now uses the matrix inside the file's own `<Sample>`, or the file's
    `$SPILL` (FlowJo's Acquisition-defined) when the workspace gives it none.
    Several same-named matrices are no longer collapsed into the last one.
  - **Editor.** Opening a `.wsp` applied each FCS's `$SPILL` instead of the
    workspace's matrix for that sample. A reopened session, a sample moved
    to another window and a workspace re-run silently went back to `$SPILL`,
    discarding a matrix the user had applied. Each now uses the matrix the
    sample was compensated with. A sample restored from a processed CSV keeps
    its matrix and the link to its FCS.
- **FlowJo gate coordinates are converted to and from OpenFlo's display
  scale.** A `.wsp` holds gates in linear intensity, while the editor and
  `openflo-run` keep gates in the stored (e.g. logicle) coordinates. Nothing
  converted between them:
  - an imported `FL1-A > 1000` selected 0 events where FlowJo counts 7,653;
  - an exported logicle threshold of 0.454 reached FlowJo as an intensity of
    0.454, so FlowJo counted 14,087 events where OpenFlo counts 7,653.

  Import (workspace and template) and export (editor and `--export-wsp`) now
  convert per channel. Bounds convert exactly. Polygon edges are subdivided,
  and ellipses are traced as polygons. A channel of unknown scale is left
  unconverted, with a warning. Importing also keeps sibling gates on one
  channel: one workspace's 5 gates arrived as 3, with a child moved under
  the wrong parent.
- **GeoMean and rCV follow FlowJo's definitions.** These change the
  statistics table and its CSV.
  - rCV is now 100 × ½ (P84.13 − P15.87) / median. The MAD form used before
    read 74% where FlowJo reports 89% on a skewed population.
  - GeoMean on a transformed channel is the mean in display space,
    back-transformed. It used to drop every non-positive event, so a dim
    population read 212 where FlowJo reports 84.
- **Differential abundance is calibrated.** The negative-binomial test gave
  a false positive in 24% of no-difference 3-vs-3 comparisons at the 5%
  level, and in 64–84% for nested gates. It solved the Poisson score and
  used one dispersion for every population, and nested parent gates pulled
  that dispersion to almost zero. Each population now has its own NB fit
  and dispersion, with a likelihood-ratio test on an F(1, df) reference.
  Simulations give 5–6% false positives, and rows gain a `df` column.
  One sample per group now gives no p-value.
- **One fold-change direction: log2(B / A) everywhere.** `differential_test`
  alone gave A over B, so one comparison showed opposite signs in two
  windows. A group mean of 0 now gives ±inf, not ±29.2 from a 1e-9
  pseudo-count.
- **Absolute counts use the bead and sample volumes and the dilution.**
  50 µL of beads at 1,000/µL in 100 µL of blood read 2,000 cells/µL where
  1,000 is right. With no volumes entered, the result is unchanged.
- **`compare_conditions` compares populations, not cluster numbers.**
  Samples clustered one by one number their clusters independently, so
  cluster 0 could be CD4 cells in one sample and CD8 cells in another: a
  CD4 split of 80% vs 20% read 80% vs 80%. The compared samples are now
  clustered together first. `openflo-run` already did this.
- **Compensation matrix files.**
  - A `$SPILL` that names its channels by parameter number now compensates.
    Before, nothing matched and the sample stayed uncompensated.
  - A matrix in percent (diagonal ≈100) is converted, with a warning, from
    any source. Before, it left every channel at 0.01×.
  - CSV rows are matched to the header by their labels.
  - Header-only CSVs from FlowJo now read.
  - A `.wsp` with no matrix returns `(None, None)`, as documented.
- **Optimize compensation is unbiased.** It now uses the difference of the
  positive and negative medians and drops saturated events. On bead peaks
  the estimate was 0.158 for a true 0.20, and 0.63 with 3% of events
  saturated; it is now 0.200.
- **Compensation QC** ranks spillover by magnitude relative to each source's
  own signal. A −0.35 entry ranked below +0.04.
- **Spectral unmixing.**
  - The editor unmixes what the detectors measured, i.e. the values before
    compensation and transform. It used to read compensated logicle values
    (median abundance error 36–54%).
  - The spillover spread matrix uses the standard formula, net of the
    negative population. It overstated spread 4–6× when the control was
    mostly negative, and understated it at 0.58× with non-negative
    unmixing.
  - `run_qc` drops the same events from `raw`, so `--unmix` no longer
    unmixes events that QC removed.
- **Values reported on the linear scale.** Several outputs carried logicle
  coordinates as intensities:
  - CLI `<sample>_stats.csv` and `compare_shared_clusters.csv` medians read
    0.43 / 0.75 where 796 / 20,104 is right;
  - the trajectory trends export;
  - the AnnData export, which keeps X and adds a `linear` layer and each
    marker's transform;
  - the FMO and auto-gate status lines, which now give the linear cut;
  - the heatmaps, which now say they are on the display scale.
- **GPU logicle** no longer clamps values above ~7.4×10⁵ (error 0.16 →
  2×10⁻⁸).
- **Scatter, Time and instrument channels are recognised in any case**
  (`TIME`, `fsc-a`, Beckman `FS INT`/`SS INT`, Sony `BSC-A`, CyTOF
  `Event_length`…). They were logicle-transformed and clustered as markers.
- **Switching a channel to 'log'** now asks first and names how many events
  at or below zero it will empty.
- **Gating.**
  - A threshold counts `x >= value`, as Gating-ML and FlowJo do. On integer
    data events exactly on the cut were lost: 50 vs FlowJo's 60. This
    includes FMO `_pos` flags.
  - A gate drawn to the end of an axis is open there, so the negative
    events piled on the axis floor are inside. A rectangle from the corner
    counted 271 of 2,543 events.
  - Axis ticks and the range dialog are in intensity, not stored logicle
    units.
  - A `.wsp` template applies one sample's gate tree, not every sample's.
- **Compare workspace.**
  - A gate on a bare (uncompensated) parameter is counted on uncompensated
    values, as FlowJo does: 5,216 → 8,413.
  - A population under a gate OpenFlo cannot read is reported as an error.
    It used to be re-rooted and counted.
- **Cancel stops a Workspace run's whole process tree on Linux and macOS.**
  Before, it stopped only the job process, so PhenoGraph's worker pool and
  the Louvain binaries kept running. Windows already killed the tree.
- **Events removed by the editor's load QC are reported** in the load status
  and the `.wsp` export warning. FlowJo has no such step, so its counts
  include them.
- **Ellipses drawn in FlowJo are imported.** FlowJo stores such an ellipse
  as foci and edge points in its display space. The import (workspace,
  template, Compare workspace) now converts it with the sample's own axes:
  exactly on linear axes, and as a 64-vertex polygon on logicle and biex axes
  (FlowJo's biex lookup table). Before, it was dropped and each population
  under it counted every event the ellipse excluded.
  - An ellipse on any other axis (log, arcsinh, a linear gain other than 1)
    becomes a new gate kind, `flowjo_ellipse`. It counts no events, its
    populations stay under it, the gate list and status bar flag it, and an
    export to FlowJo writes it back as FlowJo drew it, with its axes.
  - **Session files:** the `.flowsession` keys and schema version are
    unchanged (v1), and older sessions load as before. A session can now
    contain a `flowjo_ellipse` gate. An older OpenFlo does not know the kind
    and lets every event through it, so open such sessions in this version
    or later.
- **Single-stain auto-detect** (Optimize compensation). A marker name in the
  channel no longer decides the match (`CD4 FL3-A` took `FL5.fcs`), `-A` and
  `-H` channels of one fluor share its control, and joined names match
  (`AF647`, `CD3FLA`, `eF450`, `compFLA`). A file that two fluors fit
  equally is reported, not assigned.

## [2.6.1] - 2026-10-02

### Fixed
- **FlowJo round trip, measured against FlowJo 10.10.2.** FlowJo opened,
  computed and saved synthetic probe workspaces and OpenFlo exports with no
  manual steps; each FlowJo behaviour below comes from those saved files.
  - **Ellipse gates.** A workspace with an ellipse gate lost every sample that
    carried it, with no message. Ellipses are now exported as 64-vertex
    polygons.
  - **Quadrants.** A quadrant was exported as a QuadrantGate, which FlowJo
    counts as the whole parent. It is now four rectangle gates in FlowJo's own
    form, with each open side left unbounded, and a child gate stays under its
    own sector. Importing FlowJo's own quadrants also failed: their sectors
    have one bound per side, and the reader skipped every such rectangle.
  - **Fluorescence gates were applied to uncompensated data in FlowJo.** They
    were exported under the raw channel name, which FlowJo reads as the raw
    parameter. They are now written as `Comp-<channel>` for each channel the
    sample's own matrix compensates.
  - **Per-sample `<Keywords>`.** Without the FCS TEXT in each sample, FlowJo
    keeps the sample but computes none of its populations.
  - **Time gates were 100× off** across the `.wsp` boundary. FlowJo works in
    seconds: ticks × the FCS file's own `$TIMESTEP`, or ($ETIM − $BTIM) / last
    tick without one, even when the workspace says otherwise. Export and
    import now convert the same way.
  - **Compensation.** `read_compensation_matrix` found no spillover in any FCS
    file, because flowio lower-cases keywords. It now reads SPILL, and prefers
    it over `$SPILLOVER`, as FlowJo does. Each exported sample carries its own
    matrix, so a run that mixes files with different spillover no longer gets
    one file's matrix applied to all.
  - **Import of a lower edge near the bottom of an axis.** FlowJo treats such
    an edge as open. Imported gates now do the same, so an imported gate no
    longer undercounts by the events below the axis. The writer warns about
    each exported edge FlowJo will open.
  - Polygon counts still differ: by about 2% for scatter polygons and 3-7%
    for exported ellipses. See "Where FlowJo and OpenFlo count differently" in
    the README.

## [2.6.0] - 2026-09-10

### Added
- **Seed phrases.** The run seed accepts a word or phrase as well as a number,
  so a run can be named (`pilot run 3`) instead of remembered. Hashed with
  blake2b rather than `hash()`, because Python randomises string hashing per
  process: a `hash()`-based phrase reproduces perfectly inside one session and
  silently stops between sessions, which surfaces as unexplained drift in
  results rather than as an error. The workspace seed field previously ran
  through an int-only validator that discarded unparseable input without
  saying so.

- **Embedding kernels compile off the critical path.** UMAP sets `cache=True`
  on none of its 114 numba kernels, so every process that embeds recompiles
  them — 18 to 29 seconds — and the workspace runs each unit in a fresh child.
  A run clusters first, and clustering is compiled C that releases the GIL, so
  the compile now happens alongside it. Measured on 30k events, Leiden + UMAP
  in one child: 52.2s to 46.3s, with clustering time unchanged and every
  result checksum identical. The embedding dialog warms on open too, so
  choosing methods pays for the compile instead of Run stalling.

- **"Fast graph" — an optional pruned neighbour graph, default off.** Links
  only kNN pairs, as PhenoGraph and Seurat do, instead of every pair sharing a
  neighbour. On separable populations it wins on every measure and is 6x
  faster (8 clusters vs 6 where 8 were planted, ARI 0.9545 vs 0.9487,
  homogeneity 0.9220 vs 0.8964, Leiden 0.8s vs 5.0s). On heavily overlapping
  populations the two disagree substantially and pruned scores worse on ARI —
  it splits populations the dense graph merges. Off by default because
  switching would change every clustering result already produced;
  `scripts/bench_snn_prune.py` regenerates the comparison.

### Changed
- **`run_louvain` default `restarts` 20 → 5.** The old default was justified
  by a docstring table that did not survive re-measurement. ARI at 1, 5 and 20
  restarts sits within 0.0014 on 20,000 events, so no count in that range is a
  measured optimum; 5 keeps some of the exploration restarts exist for at a
  quarter of what 20 cost. The docstring now says outright that 1 loses almost
  nothing measurable.

### Fixed
- **The public-mirror scrub gate could pass a leak.** A file that was not
  valid UTF-8 was skipped rather than scanned, so a forbidden token in a
  latin-1 file passed untouched; and the email allowlist was matched against
  the whole line, so one allowlisted token shadowed every address beside it.
  Both closed, with binary-by-content files skipped deliberately so the new
  fallback cannot decode a `.pyd` into spurious hits.

- **The GUI guard only protected tests that remembered to call it.**
  `OPENFLO_REQUIRE_GUI=1` exists so a CI leg cannot go green having tested no
  GUI. Measured with Tk deliberately broken, 55 GUI tests still skipped
  silently. It is now a pytest hook that sees every skip however the test
  wrote it, and probes Tk before converting anything so an xdist race still
  skips.

- **README told everyone to clone a private repository.** The install
  instructions pointed at `ChironTheCentaur/openflo`, which is private, and
  the public mirror carried that line verbatim. Now points at the public
  mirror, with relative links made absolute so they resolve on PyPI.

- The "Fast graph" checkbox pushed the run panel's widest row past its width
  cap and clipped the toolbar on Linux, where font metrics are wider than on
  Windows.

- `run_louvain`'s docstring reported measurements taken on a prototype that
  partitioned a different graph; every figure was wrong. `_snn_jaccard_graph`
  described itself as "the PhenoGraph / Seurat construction", which it is not
  — those bound the edge set at n*k, while this links every pair sharing a
  neighbour (6,106,544 edges against 297,138 at 20k events, k=30).

- The comment justifying the threaded `job.pkl` write claimed it was
  disk-bound. It is roughly half CPU, and that half holds the GIL. The fix
  works for a different reason — pickle releases the GIL for numpy's large
  buffer writes — now measured directly instead of inferred.

### Reverted
- **Parallel UMAP neighbour search.** Building the kNN with
  `pynndescent(n_jobs=-1)` and passing `precomputed_knn` is about 10% faster
  and was reverted: pynndescent's parallel NN-descent is deterministic only at
  a fixed numba thread count, so a seeded embedding became machine-dependent.
  An exact kNN keeps both properties but measured 1.03x at 100k events — the
  neighbour search is not the bottleneck, the seeded layout optimisation is.

## [2.5.0] - 2026-09-09

### Added
- **`FlowSample.run_louvain()` — Louvain community detection that is actually
  reproducible.** PhenoGraph's Louvain shells out to the Blondel binaries,
  which seed themselves `srand(time(NULL) + getpid())`; the PID half is
  assigned by the OS, so that path cannot be pinned from outside the process.
  igraph — already a pinned dependency — implements Louvain in-process with a
  settable RNG, so here the seed is ours.

  `restarts` preserves what makes PhenoGraph's Louvain good rather than merely
  fast. A single Louvain run lands in whatever local optimum its node ordering
  leads to; PhenoGraph re-runs it ~28 times and keeps the best modularity. This
  does the same with a **deterministic seed sequence** (`random_state`,
  `random_state + 1`, …) — the exploration is preserved and the answer is still
  identical every time.

  Measured on 20k events, 8 overlapping populations, k=30, against the
  PhenoGraph binary (57.3s, Q=0.5887, 11 clusters, ARI 0.3187 vs planted
  truth, **not** reproducible):

  | restarts | time | Q | ARI vs truth |
  |---|---|---|---|
  | 1 | 2.6s | 0.5770 | 0.3217 |
  | 5 | 13.4s | 0.5841 | 0.3393 |
  | **20** (default) | **47.5s** | **0.5877** | **0.3576** |
  | 40 | 92.9s | 0.5877 | 0.3576 (converged) |

  At the default it matches the binary's modularity, finds the same number of
  clusters, scores **better** against the planted truth, runs slightly faster —
  and is reproducible. No subprocess, no clock, no PID, and no per-platform
  native shim.

### Changed
- The shared-nearest-neighbour / Jaccard graph construction is extracted into
  `_snn_jaccard_graph`, used by both `run_leiden` and `run_louvain`. They now
  differ only in how the graph is *partitioned*; a difference in how it was
  *built* would have made their results quietly incomparable.

### Fixed
- The workspace-sizing test asserted pixel counts that held only on Windows —
  the same toolbar needs 343px on Linux against 336px on Windows, so it failed
  CI on py3.11. It now asserts what the width floor is responsible for (the
  panel receives everything the 60% cap allows) rather than a measurement taken
  on one machine.

## [2.4.9] - 2026-09-09

### Changed
- **Clustering is now reproducible by default.** PhenoGraph's default community
  detection is Louvain, run through the Blondel reference *binaries* shipped
  inside the package. Those expose no seed at all — `community.exe` accepts only
  `-w -p -q -l -v -h`, and are driven in a restart loop whose stopping rule
  includes `(time.time() - tic) < time_limit`. So the result depended on both
  an unpinnable RNG **and how fast your machine was**.

  The seed is `srand(time(NULL) + getpid())` (`main_community.cpp:121` in the
  Blondel v0.2 source the binaries are built from), feeding a shuffle of the
  node traversal order in `one_level()` (`community.cpp:295-302`). **The PID
  half is assigned by the OS**, which rules out pinning the result by injecting
  a fixed or stepped sequence of clock values: **20 runs on identical input,
  all finishing inside one second, produced 20 distinct partitions** — same
  `time(NULL)`, different PIDs.

  Measured on 50 000 events with overlapping populations: two runs of the
  default, same data and same `random_state`, agreed only to **ARI 0.76** —
  the labels genuinely differed. An analysis that changes when you re-run it is
  hard to put in a methods section.

  The default is now PhenoGraph's *seeded Leiden* backend, which calls
  `leidenalg.find_partition(..., seed=...)` in-process: deterministic by
  construction, no subprocess, no timing-dependent loop. It was also **~1.5x
  faster** (63s vs 95s on that fixture) and equivalent against planted ground
  truth (ARI 0.4905 vs 0.4990).

  **This changes results.** Leiden is the corrected form of Louvain — it cannot
  emit internally disconnected communities — not a reimplementation of it: on
  ambiguous data the two agreed only to ARI 0.74, giving 7 clusters against 9.
  Pass `reproducible=False` (or `--no-reproducible`) to restore Louvain for
  reproducing prior output, matching published PhenoGraph results, or using the
  GPU path (cuGraph's Louvain is likewise unseeded). `--reproducible` is kept as
  an accepted no-op so existing scripts keep working.

### Fixed
- **`import openflo.cli` no longer reconfigures `sys.stdout`.** It applied the
  UTF-8 console guard as an *import side effect*, changing the stream's error
  handler for the whole process. That broke pytest-xdist outright — workers talk
  to the controller over stdout via execnet, so importing this module inside a
  worker corrupted the channel and killed it with `EOFError: expected 1 bytes,
  got 0`, taking an unrelated test down with it. The same hazard applied to any
  notebook or embedding host importing it as a library. The guard now runs only
  in `main()`, which owns the process's streams — and still covers `--help`,
  which the import-time call did not.

## [2.4.8] - 2026-09-09

### Changed
- **Loading is ~3x faster and uses half the memory.** Every sample was copied
  twice on load — once when pandas materialised the event array, and again to
  give `data` its own copy of `raw`. Neither was needed. Measured on 8 files of
  2M events x 18 channels: **2.25s / +2304 MB → 0.75s / +1152 MB**. Projected
  to a 25-file session: **7.0s / 7.2 GB → 2.3s / 3.6 GB**. A single 2M x 18
  file loads in 0.08s, down from 0.34s.

  The memory halving matters more than the seconds. Holding 7 GB of resident
  frames is where a machine starts paging, and paging is what makes loading
  *feel* slow long after the CPU work is done.

  How: flowio returns an `array.array` supporting the buffer protocol, so
  `np.asarray` was already a free view — `pd.DataFrame(..., copy=False)` stops
  pandas duplicating a buffer nothing else references. And `data` is now a
  SHALLOW copy of `raw`, which under pandas ≥ 3 copy-on-write is a distinct
  object that duplicates a block only when written.

  `raw` still holds the pristine detector values the `.fcs` export depends on:
  `data` is written in place in a dozen places (compensation and transforms
  among them) and none of those writes reach `raw`. Pinned by
  `tests/test_load_no_copy.py`, which fails if anyone later "simplifies" the
  shallow copy into an alias.

  No numbers change: golden 8/8, controls 22/22, dtypes still float32.

- **Ellipsoid gates use flowutils' compiled `gating_c`** — bit-identical
  (0 of 1,000,000 events differ, same inclusive-edge rule) and ~1.4x faster,
  and it puts polygon and ellipsoid geometry in one library.

## [2.4.7] - 2026-09-09

### Fixed
- **Adjacent interval and rectangle gates silently LOST every event on their
  shared boundary.** Both kinds used fully-open bounds (`lo < x < hi`), so two
  neighbouring gates — `[0,10]` and `[10,20]` — each excluded a value of
  exactly 10 and those events vanished from *both* populations. Frequencies
  then failed to sum. Measured on integer `$DATATYPE I` data: **14.3% of
  events lost** between two adjacent intervals, and a pair of rects covering
  `x ∈ [0,20]` captured only 77.5% of it. Bounds are now half-open `[lo, hi)`,
  matching Gating-ML's RectangleGate convention and the polygon rule fixed in
  2.4.6, so adjacent gates partition with no gaps and no overlaps.
- **The same region gated differently as a rect than as a polygon** — 823 of
  20 000 integer events on a 10×10 square. Both now use the same convention
  and agree exactly.
- **Quadrant gates no longer need the `nextafter` workaround.** The Gating-ML
  quadrant importer nudged each divider down by one ULP so a strict `>` would
  still keep events sitting exactly on it. Half-open bounds do that properly,
  so the hack is removed — and it would now actively *cause* a double-count.
  Verified with 3 410 events on a divider (including a pile-up at exactly
  zero, i.e. `arcsinh(0)`): all four quadrants tile exactly, summing to 100%.

  **Who is affected:** continuous float data is unchanged (0 of 200 000 events
  differ), so ordinary FCS gating and the golden baseline are untouched. This
  only moves events that land on exact coordinates — integer `$DATATYPE I`
  channels — and there they were previously being dropped. `threshold` gates
  are deliberately unchanged (`> value`): a threshold is a cut, not a region,
  and its NOT-complement already partitions exactly.

### Changed
- `tests/test_gating.py` — the test that pinned "interval is strictly between"
  now pins the half-open rule, and gains three property tests: adjacent gates
  partition, a rect equals the identical polygon, and quadrants tile without
  the removed hack. Reverting the fix turns all four red.
- GUI tests now distinguish a genuinely broken Tk from a transient one. The
  fail-closed guard added alongside 2.4.6 could turn an intermittent Tk
  start-up race under `pytest-xdist` into a red build; it now retries once and
  only fails when Tk is really unavailable, so a silent coverage hole is still
  caught without crying wolf.

## [2.4.6] - 2026-09-09

### Fixed
- **Polygon gates no longer double-count events on a shared boundary.** Gating
  used `matplotlib.path.Path.contains_points`, whose treatment of points lying
  exactly ON an edge is wrong for gating in three ways, all measured rather
  than argued:
  - **It double-counts a shared edge.** Two gates meeting on a line both
    claimed every point on it. Over a quadrant split of integer-valued events,
    902 of 20 000 landed in two populations at once and the four quadrants
    summed to more than 100%.
  - **It depended on winding.** The same square drawn clockwise and
    anticlockwise gave different answers on its boundary — so the same gate
    could include different events depending on the direction the user happened
    to drag the mouse.
  - **Its rule was not self-consistent**: for an axis-aligned square it
    included three edges and excluded the bottom; for the same square rotated
    45° it included all four.

  Gating now uses flowutils' compiled `gating_c`, which implements the standard
  half-open convention — a point on a "lower/left" edge is inside, one on an
  "upper/right" edge is outside — so adjacent gates tile with no gaps and no
  overlaps, which is the property quadrant gating depends on.

  **Who is affected:** on continuous float data the two rules agree *exactly*
  (0 of 200 000 events differed), so ordinary FCS gating is unchanged and the
  golden baseline did not move. They diverge only where events land on exact
  coordinates — integer `$DATATYPE I` channels, where 6.96% of events sit on a
  gate line and matplotlib was the rule double-counting them. If you gate
  integer-valued channels with adjacent or quadrant gates, your population
  counts change, and they change to the correct values.

### Changed
- Polygon gating is **5–12x faster** as a side effect: at 1M events a normal
  gate went 172 → 32 ms and a tight gate 163 → 14 ms. The bounding-box
  prefilter added in 2.4.5 has been REMOVED — with the faster crossing test,
  building the prefilter mask costs more than it saves (48 ms vs 32 ms).
- `tests/test_polygon_prefilter.py` is now `tests/test_polygon_gating.py` and
  asserts the correctness *properties* — partitioning, winding invariance,
  vertex-order and translation invariance — rather than agreement with any
  particular library, so it stays meaningful if the backend changes again.

## [2.4.5] - 2026-09-09

### Changed
- **Polygon gating is ~3x faster on a real gate hierarchy, with bit-identical
  results.** Polygon gates were the most expensive step on the default path
  (~172 ms per gate per million events), and a hierarchy evaluates one per gate
  per descendant. A point outside the polygon's bounding box cannot be inside
  it, so those are now rejected with two comparisons per axis instead of a full
  crossing test; everything that survives goes through the same matplotlib
  call. Measured on a 12-gate hierarchy over 500k events: **873 ms → 265 ms**,
  masks identical. The gain scales with how tight the gate is — 13x for a gate
  covering ~4% of the plot, 1.6x at 50% — which is the right way round, since
  tight child gates deep in a tree are evaluated most often.

  This is a pure speed change: `tests/test_polygon_prefilter.py` pins the
  results against matplotlib on vertices, edge midpoints, collinear points,
  concave notches, clockwise winding and flow-scale magnitudes, because a
  polygon gate decides which cells are in a population.

### Notes
- **`flowutils.gating.points_in_polygon` was evaluated and deliberately NOT
  adopted**, despite being ~5x faster again and already compiled and already a
  dependency. It disagrees with matplotlib on points lying exactly ON a
  boundary — vertices, edge midpoints, collinear points — which is not
  hypothetical for integer `$DATATYPE I` channels, whose events land on exact
  coordinates. Adopting it would silently move boundary events between
  populations and change every downstream frequency, so it needs a deliberate
  re-baseline rather than a drop-in swap. The reasoning is recorded at the call
  site and in the tests so the trade-off is visible to whoever next looks for
  speed here.

## [2.4.4] - 2026-09-09

### Fixed
- **The secondary windows had no hover help at all.** The editor gained
  tooltips early; the thirty `ui_*` dialogs never did — an audit found **zero**
  tooltip calls against ~105 interactive controls, so Preferences,
  Compensation, Frequencies, Auto-gate, Statistics and the rest offered nothing
  on hover. That is the wrong way round: the main window's controls are seen
  constantly and learned by repetition, while a dialog's options are met once a
  month and forgotten in between. Every actionable control in every dialog now
  carries help that says what it *does* and what changes if you use it —
  %Parent vs %Total, Transparent vs Translucent export backgrounds, why the
  non-parametric test is the default, what the FMO percentile trades off.
  Nothing was wrong with the tooltip machinery itself; it was simply never
  called outside the editor.
- **The docked Pipeline Workspace opened clipped, and squeezed the plot.** Its
  `Group ▾` menubutton lost its arrow, and `res`, `PHATE` and `Reproducible`
  were cut off at the panel edge. Three causes: the status line had no
  `wraplength`, so it reported its whole 456 px of text as its required width
  and — being the widest child — made that the panel's requirement; the toolbar
  was gridded without `sticky`, so it centred and lost content off *both* edges
  at once; and the reveal used a guessed 320 px floor when the toolbar needs
  336. The floor is now measured from the panel itself, so it stays correct as
  controls change.
- **Docking the workspace no longer takes its width out of the plot.** At the
  default window size that left the plot column ~512 px against control rows
  needing ~754, clipping the axis combos, `Auto-gate` and `Show cleaned-out
  events` — controls the user never asked to give up. The window now grows when
  the screen has room, and shares only when it does not.

### Added
- `tests/test_dialog_tooltips.py` — asserts every actionable dialog control has
  hover help, and that revealing the workspace clips neither its own toolbar nor
  the plot's controls. All three tests were verified to fail against the code
  they replaced.

## [2.4.3] - 2026-09-08

### Fixed
- **`openflo-selftest` crashed instead of reporting on a legacy Windows
  console.** Its results table prints check marks, which cp1252 cannot encode,
  so the command whose whole purpose is to say whether an install reproduces
  reference behaviour raised `UnicodeEncodeError` and reported nothing. The
  same fault was found in `openflo-doctor --help` **despite** that module
  having a guard — the guard ran after `parse_args`, and argparse prints help
  and exits from inside it — and in `openflo-compare`, `openflo-voltage` and
  `openflo-synth`, which had no guard at all. Every entry point now calls a
  shared `force_utf8_streams()` before building its parser.
- **The declared `psutil` floor could not be installed on Linux.** psutil
  5.9.0-5.9.3 publish Linux wheels only up to cp310, so Python 3.11+ had to
  build it from source, which needs a C compiler. The floor is now 5.9.4, the
  first release shipping a `cp36-abi3` wheel that covers every supported
  Python.
- **The declared `matplotlib` floor could not be resolved at all.** matplotlib
  3.8.0-3.8.3 declare `numpy<2`, which cannot be satisfied alongside this
  project's `numpy>=2.0`. The floor is now 3.8.4, the release that dropped the
  cap.

### Changed
- **The eight shared core dependencies are declared as ranges, not exact
  pins** (numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, openpyxl,
  psutil), so `pip install openflo` can coexist with an environment that
  already has a scientific stack rather than downgrading it. Each floor was
  found by testing, and the evidence is recorded per-dependency in
  `docs/PYPI_READINESS.md`. `requirements.txt` still pins the exact tested
  stack — that is what CI and `openflo-doctor` check against, and it is
  unchanged. The six leaf dependencies nobody else competes for (FlowIO,
  FlowUtils, PhenoGraph, umap-learn, igraph, leidenalg) remain exact pins,
  because their versions move OpenFlo's numbers.

### Added
- **CI installs the built wheel at both edges of every declared range** — a new
  `install` job across {ubuntu, windows} x {floor dependencies on Python 3.11,
  newest resolvable on 3.12}. It builds the wheel, installs it the way a user
  does (no editable install, no `--no-deps`), and then requires the installed
  artifact to reproduce the golden baseline and pass the response controls.
  This closes two gaps: an editable install imports from `src/`, so missing
  package data was invisible, and nothing previously installed the floor of any
  declared range. The floor pins are generated from `pyproject.toml` by
  `scripts/lowest_direct_requirements.py`, so they cannot drift from what is
  declared. All three bugs fixed above were found by this job.

## [2.4.2] - 2026-09-08

### Fixed
- **Starting a run no longer stalls on labelling events.** `prepare_unit` tags
  every event with its source group and sample — one short string repeated
  across a whole member. Assigning those as object-dtype columns materialised
  millions of Python string references and was, on a 3M-row unit, **415 ms of
  the function's 531 ms** (the concat itself was 80 ms), then paid again when
  the frame is pickled for the child process. As categoricals: 604 → 111 ms of
  UI-blocking work, 730 → 414 MB in memory, and the job file 3044 → 803 ms to
  write. The tag values are unchanged.
- **Downsample-propagate gave a different answer depending on which sample
  finished loading first.** The option trims every loaded sample to the smallest
  enabled one — but each arriving sample was compared against the floor of
  whatever had loaded *so far*, and that order comes from a thread pool.
  Measured on four samples of 50k/40k/30k/20k events: loading them
  largest-first trimmed **nothing at all**, smallest-first trimmed **everything
  to 20k**, and an interleaved order gave a mix. The same session resumed twice
  could hold different event counts, and every frequency computed from them
  would differ. The trim now happens once over the whole set, sharing its
  definition with the toggle that documents the behaviour.
- **A log histogram threw away events it could have shown.** The log floor was
  `max(lo, hi * 1e-6)`, which raised a perfectly good *positive* lower bound to
  six decades below the top of the range — on an all-positive channel spanning
  1e-3 to 1e6 that put **half the events off the bottom of the plot**, silently.
  The clamp is only needed when there is no positive lower bound to use. What a
  log axis genuinely cannot show — non-positive values, routinely a third of a
  compensated channel — is now stated on the figure itself, so an exported panel
  carries it too, and the note stays silent when nothing is hidden.

### Changed
- **Starting a pipeline run no longer freezes the window while it stages.**
  `_launch_next` built the run unit AND serialised it to `job.pkl` on the Tk
  thread — the code even called it "cheap (main)". The write dominates:
  measured here, 569 ms for a 20-sample x 200k-event run (336 MB) and 1264 ms
  for 8 x 1M (672 MB), all of it blocking the UI. The write now happens on a
  worker and the child process launches when it completes.
  **Only the write moved.** `prepare_unit` deliberately stays on the Tk thread:
  it reads the editor's loaded samples, which the user can mutate, so running
  it concurrently would introduce the same read-during-write race that was
  fixed in the plot path. Its share is the smaller one (concat + tagging, 250 of
  the 1720 ms at 8 x 1M) and removing it needs a snapshot design, not a thread.

## [2.4.1] - 2026-09-08

### Upgrading — results that legitimately change

This release corrects analyses, so re-running work done on an earlier version
can give different numbers. Nothing needs migrating: the session format is
unchanged and old sessions open normally. What follows is where to expect a
difference, and in which direction.

- **Event counts go UP where auto-clean was removing events for no reason.**
  Four separate causes, each measured on a sample with no actual fault: an
  integer-valued channel (`$DATATYPE I`) lost **38%** to reported drift; one
  dead or unused detector removed **100%**; a sample QC'd after clustering or
  FMO positivity lost **12.4%** (a cluster label) to **49.8%** (a positivity
  flag); and a coarsely quantised viability channel cost **46%** of an all-live
  sample. Those events are now kept, so any frequency computed from them
  shifts.
- **Gates on a LOG-scaled channel select FEWER events.** A non-positive value
  has no logarithm and is now `NaN` rather than `0.0`. Previously such events
  were placed at raw intensity 1.0 — above every genuinely positive event
  dimmer than 1.0 — so a negative-side gate was collecting them. They now drop
  out of gates, medians and plots. If a marker-positive frequency falls, this
  is the likely reason, and the old number was the wrong one.
- **Condition-comparison group means go DOWN for patchy populations.** A
  cluster absent from a sample now contributes 0% instead of being left out of
  the average. A population found in one of three samples at 10% was reported
  as 10%; it is now 3.3%. The table also gains an `n_samples` column, and
  `sd_pct` is now a real number where it used to be `NaN`.
- **MEM scores go UP when a very small cluster was present.** A cluster with no
  measurable spread was taking the top of the scale and compressing every other
  population; measured, three real populations recovered from 4, -5, -5 back to
  8, -10, -9. Marker labels can change as a result.
- **Doublets are removed from transformed scatter.** If FSC-A/FSC-H had been
  arcsinh- or logicle-transformed before auto-clean ran, the doublet filter was
  a no-op and kept them all.
- **A "NOT" gate no longer contains events it could not measure.** The
  complement population shrinks, and a marker's positive and negative
  populations no longer sum to the whole sample when some events have no
  reading — which is the honest arithmetic.

Sessions saved by an earlier version still load, including their processed-data
sidecars: sample names that had to be sanitised now get a different sidecar
filename, and the loader looks for both.

### Changed
- **Five more, in file formats and the auto-clean filters.** A FlowJo
  workspace import *discarded every population name* — the name lives on the
  enclosing `<Population>` element, not the `<Gate>` inside it — so a
  40-population workspace arrived fully unnamed while its geometry survived
  intact, which is why a round trip looked like it worked. A compensation
  matrix whose *channel name contained a comma* (a `$PnS` description like
  "CD4 FL3, clone SK3" is ordinary) wrote a file this same module then
  refused to read. Standards-conformant Gating-ML `-INF` bounds reached the
  session file as `-Infinity`, which *RFC 8259 forbids* — valid to Python,
  rejected by `JSON.parse` and `jq`. An *unusable reference spectrum* (a
  single stain dimmer than the unstained control clips to all-zero) was
  reported as cosine similarity 0.0 against every other fluor, i.e.
  "maximally distinct, trivially unmixable", so the panel was declared free of
  problematic pairs *because* one fluor had no spectrum. And the *auto-clean
  doublet window was a no-op on transformed scatter*: it is a fixed fraction
  of the median ratio, but that ratio's spread collapses from 14.5% to 1.7%
  after an arcsinh bake, so all 4,000 planted doublets were retained where
  linear scatter lost all 4,000.
- **Seven more places where the wrong events were selected, deleted or
  counted.** Every one was reproduced and measured before it was touched.
  *Acquisition QC read our own analysis output as a detector*: the denylist had
  fallen behind the columns the app writes, so a `leiden` column made the margin
  filter delete the whole top-numbered cluster (12.4% of a clean sample) and an
  FMO `<channel>_pos` flag deleted every marker-positive event (49.8%).
  *Two samples could be handed the same session sidecar* — `Tube 01 Rep
  A` and `Tube_01_Rep_A` sanitised to one filename — and because
  restore prefers the sidecar over the raw FCS, one sample silently came back
  holding the other's events, clusters and compensated values.
  *A cluster absent from a sample was treated as unmeasured rather than 0%*, so
  a population found in 1 of 3 samples at 10% was published as the group's 10%
  instead of 3.3%.
  *A boolean gate that could not resolve its operands admitted everything*,
  turning a "NOT X" population into the entire sample (20,000 events where
  10,004 was correct); it now fails closed, and `apply_region_gates` passes the
  gate list so operands actually resolve.
  *A NOT gate adopted every event it could not measure* — 2,000 events with no
  reading made up 20% of a CD3-negative population, while the two gates still
  summed to the sample total so the result looked self-consistent.
  *The `log` transform folded every non-positive value onto 0.0*, i.e. raw
  intensity 1.0, ranking the dimmest events above every genuine positive below
  1.0 and mis-assigning 32,620 of 100,000 events; its inverse separately
  destroyed every value at or below raw 1.0 on a round trip, which runs
  whenever a channel's scale is changed.
  *A comb was mistaken for a bimodal distribution*: an integer channel spread
  over 256 bins leaves most of them structurally empty, and a zero bin between
  two comb teeth satisfies the "is this really bimodal" test, so the auto-clean
  viability filter deleted 46% of an all-live sample — whether it fired at all
  decided by how the bins happened to line up.
- **Batch-correction QC reports what it cannot measure (hardening, not a live
  bug).** `CytoNorm.qc` returned `0.0` — the *best* score on a lower-is-better
  scale — for a channel with no usable events, and raised `Distribution can't
  be empty` when no event was finite in every channel. Both are now NaN with a
  warning. To be precise about the scope: neither was reachable from the
  shipped call paths, because both callers pass `qc()` exactly the events they
  just fitted and `fit()` rejects that input first. Measured distances for real
  data are unchanged.
- **A cluster with no spread no longer sets the scale for the whole MEM
  table.** MEM scores a population as `|median shift| + IQR_ref/IQR_pop - 1`
  and then rescales so the largest |score| maps to 10. A population with no
  measurable spread — a single event, or every event identical — has an IQR of
  exactly 0, which the epsilon guard turned into "perfectly tight", the most
  that term can reward. Since the table is divided by its own largest value,
  one such cluster compressed every real call in it: a single stray event given
  its own label pushed three well-separated populations from 10, -10, -7 down
  to 4, -5, -5. The spread term now drops out when there is no spread to
  measure, and such a population is scored on its median shift alone.
  Deliberately unchanged: a population sitting exactly at the median of a
  multimodal reference has a genuinely unstable sign under "vs all other
  cells", which is the metric's own ambiguity rather than a defect.
- **Three more places where a degenerate input was answered with a
  confident number.** The FMO
  preview substituted `-999` for a missing per-axis threshold and then drew
  four quadrant percentages from it, two of them defined by a boundary nobody
  measured — and on a compensated channel whose dim population sits near
  -2000, that sentinel fell *inside* the data and split it 67.9 / 7.0 / 23.2 /
  2.0. And a FlowJo workspace declaring spillover for only some detectors was
  accepted with the rest silently left uncompensated, because the acceptance
  check counted coefficients rather than channels. All three now report what
  they do not know, and the uncovered detectors are named.
- **Acquisition QC no longer punishes integer-valued channels, dead detectors,
  or quiet time bins.** All three came from one line: the robust outlier band
  was `median(|v - med|) + 1e-10`, and that epsilon silently redefined "no
  measurable spread" as "infinitely sensitive". On an integer channel
  (`$DATATYPE I`, very common) more than half the per-bin medians tie with the
  overall median, so the MAD is exactly 0 — and a clean, drift-free sample lost
  **38% of its events** to reported "drift", while the identical data stored as
  float lost none. The scale floor now comes from each caller's own data (a
  channel's quantisation step; sqrt(N) counting noise for an event count)
  rather than from the deviations being judged, which also stops ordinary
  Poisson scatter in low-count bins reading as a flow-rate fault. Where no
  scale exists in either place, nothing is called an outlier.
  Alongside it, the margin/saturation filter skipped its own degenerate case:
  a channel that is constant across the file has no ceiling to pile up
  against, but every event counted as "at the max" — and because margins are
  OR-ed across the panel, **one unused or disabled detector deleted 100% of an
  otherwise healthy sample**. Integer and float storage of the same data now
  produce identical QC verdicts in both directions, and real faults — a 400-unit
  clog, a saturated channel, a 7x count burst — are still caught.
- **Differential abundance now shows the sample count per group, and says so
  when the design cannot support its p-values.** The GLM borrows a dispersion
  shared across populations, so it still returns a p-value with ONE sample per
  group — and the table rendered that as significance stars with no `n`
  anywhere on screen, making a 1-vs-1 comparison look identical to a replicated
  one in a figure users export directly. The numbers are unchanged; `n` per
  group is now a column, and fewer than three samples in the smaller group
  draws an explicit note that the result is exploratory rather than evidence of
  a difference.

### Added
- **MEM annotation has a response control.** A planted marker-high population
  must score that marker positive, swapping which population carries the
  phenotype must swap the sign, a marker drawn identically for both populations
  must score near zero, and a stray one-event cluster must not compress the
  real scores.
- **The response controls are now attacked, not just run.**
  `scripts/mutate_controls.py` breaks each subsystem on purpose — compensation
  never applied, a gate ignoring its vertices, clustering collapsed to one
  cluster, QC removing a fixed 10% regardless of input — and checks that some
  control notices. All twelve attacks are caught. It paid for itself
  immediately by catching a containment check that could not fail, and the
  allow-list guard was re-keyed by enclosing function after a new fallback was
  found inheriting an unrelated entry's excuse.
- **Gating has a response control.** A polygon must recover the fraction
  planted inside it, an empty region must come back empty, a child gate must be
  the intersection with its parent, and the same events must be selected when
  the rows are shuffled or the index does not start at zero.
- **Acquisition QC now has a response control.** The golden baseline and the
  response controls between them never touched `AcquisitionQC` — the stage that
  runs on every sample, and the one that turned out to hold three live bugs.
  Four relational checks were added: a clean run is left alone, events removed
  tracks the span of a planted drift excursion, and the verdict is unchanged
  both by rounding the data and by the presence of a dead detector. The last
  two come back 45% and 100% apart against the previous release.
- **A regression guard for the "plausible number for an unknown" bug.** Six
  shipped defects in this codebase share one shape: a guard correctly notices
  the input is degenerate, then substitutes a value that reads as a successful
  measurement rather than one meaning *unknown* — r² = 1.0 for an undefined
  fit, a corrupt event at the end of a trajectory, `sd = 0` for one replicate,
  an entire sample deleted. A test now scans the analysis modules for that
  shape and fails on anything new, with a reviewed allow-list carrying a
  specific reason per site. It states its own limits (it only catches
  comparison-style degeneracy checks and literal fallbacks), checks that the
  scanner still matches the shape it was written for, and fails if an
  allow-list entry goes stale.

### Fixed
- **A trajectory is no longer rooted on an arbitrary cell.** `robust_root`
  returned index 0 when the root channel had no finite values, so pseudotime
  still came back looking like a trajectory while its origin and direction were
  meaningless. It now refuses, matching the `empty X` check beside it; the
  dialog already reports the error.
- **Unusable scatter no longer deletes the whole sample.** `filter_doublets`
  built its acceptance window from the median FSC-A/FSC-H ratio and substituted
  `0.0` when no event had a usable one — making the window `[0, 0]`, which
  matches nothing. A sample whose FSC-H is non-positive throughout was reduced
  to **zero events**, with no error and no warning. Doublets cannot be
  identified without the ratio, so the filter is now skipped and reported,
  which is what the missing-channel branch directly above it already did. The
  cell-cycle singlet gate had the identical fallback, where the effect was every
  cell scored `NA` and an empty cell-cycle result.
- **A group of one replicate no longer reports `sd = 0`.** The sample standard
  deviation divides by n-1, so it is undefined for a single value —
  `compare_groups` returned `0.0`, a confident claim of "this group had no
  variability", rendered straight into the group summary as `sd=0`. It is now
  NaN. A group that genuinely is constant still reports 0, because that is
  measured rather than assumed.
- **A corrupt event is no longer placed at the end of the trajectory, and no
  longer contaminates the trend curve.** Two halves of the same problem.
  `_geodesic_pseudotime` fills unreachable cells with the MAXIMUM distance — a
  deliberate, documented choice for a genuinely disconnected component — but an
  event with a `NaN` or `inf` coordinate is also unreachable, so it inherited
  that fill and plotted at pseudotime 1.0, indistinguishable from the most
  differentiated cell in the sample. Such events are now excluded and returned
  as NaN; a real disconnected component keeps its documented fill. Then
  `pseudotime_trends` binned them anyway: `searchsorted` sorts NaN **last**, so
  every unknown-pseudotime event was clipped into the FINAL bin, dragging the
  terminal point of the published "expression vs pseudotime" curve toward
  whatever they happened to express — measured, three such events at 1000 moved
  a last-bin mean from 1.0 to 600.4. Empty bins are still NaN rather than zero.
- **A degenerate MESF calibration no longer reports a perfect fit.** When every
  bead peak is assigned the same value — a data-entry mistake — r² is
  mathematically undefined, and `fit_mesf_calibration` returned **1.0**: the
  strongest possible "this calibration is good" signal, attached to a fit whose
  slope is ~0 and which would turn every converted value into the intercept.
  The dialog showed `R²=1.0000` and the user could apply it to every loaded
  sample. r² is now NaN in that case, and the calibration dialog refuses the
  fit and explains why. A real calibration is unchanged (the golden's
  `calibration.r2` still reads exactly 1.0), and a genuinely poor fit still
  reports r² well below 1 — the job the docstring claims for it.

## [2.4.0] - 2026-09-05

### Added
- **Response controls — `openflo-selftest --controls`.** A second synthetic
  suite that answers the question the golden baseline cannot. The golden pins
  seven numbers from one fixed dataset, so it proves *the answer did not
  change* — an implementation that ignored its input and returned those seven
  constants would pass all seven. The response controls instead assert
  *relationships between an input you vary and the output produced*: a
  spill-free negative control that must come back at zero, a spillover
  titration that must track its planted dose, a doublet titration, a planted
  composition shift that must be found with the correct sign, a ctrl-vs-ctrl
  null comparison that must find nothing, a compensation-APPLIER pair
  (identity is a no-op; the true signal is recovered at every spill level —
  the estimator checks cannot see an applier bug, which is where the 2.2.1
  transpose lived), and a clustering pair that scores
  purity against the true populations then shows it collapsing under a
  permutation control. **Nothing in the suite is a pinned number**, so there is
  no baseline to update and nothing to re-freeze — a failure is always a real
  behaviour change. `--all` runs both suites.
  Demonstrated to catch two sabotages the golden reports as 7/7 green: a
  transposed spillover matrix (the v2.2.1 bug class, which corrupted every real
  compensated analysis) and a hardcoded estimator.

### Added
- **GPU backend picker** (Preferences -> Performance). `gpu_backend` was read
  at startup and in the Preferences dialog but written by NOTHING, so the
  portable PyTorch backend (NVIDIA / AMD / Intel / Apple, incl. DirectML on
  native Windows) could only be selected through the undocumented
  `OPENFLO_GPU_BACKEND` environment variable — a shipped feature wired at one
  end and unreachable from the UI. The picker offers auto / CuPy / PyTorch /
  off, persists the choice, re-probes immediately and reports the resolved
  device. A meta-test now fails if any preference is read-but-never-written or
  written-but-never-read, so this class cannot recur.

- **Geometric mean and robust CV in the statistics table.** Fluorescence is
  approximately log-normal, so the geometric mean — not the arithmetic mean —
  is the central tendency FlowJo reports and papers cite; its absence meant
  anyone reconciling OpenFlo numbers against FlowJo was comparing different
  statistics. `GeoMean` is computed on positive values only (compensated data
  legitimately contains negatives, and clamping them to a floor would bias the
  result upward). `rCV` is the MAD-based robust CV, which unlike the ordinary
  CV survives the outliers real data carries. Both are opt-in; the default
  column set is unchanged.

### Fixed
- **The golden baseline's compensation metric never ran compensation.** It
  wrote the generator's own planted spillover matrix to a CSV, read it straight
  back, and asserted the value it had just written — a metric labelled
  "Compensation FL2 -> FL8 spill" that could not observe compensation
  being broken, and which therefore stayed green through the 2.2.1 transpose
  bug that corrupted every real compensated analysis. It now applies
  compensation to data with a known spillover baked in and reports two numbers
  that cannot both be satisfied by a degenerate answer: `residual_err` (max
  error against the true signal, relative to signal scale) and
  `signal_retained` (which a "zero everything" implementation would fail while
  flattering the residual). Verified to catch a transposed matrix, a zeroing
  implementation, and a no-op. **Baseline keys changed**: `compensation.fl2_leak`
  is replaced by `compensation.residual_err` + `compensation.signal_retained`.
- **`--update` could bless a bug as the baseline.** Re-pinning rewrites every
  golden value from the current run, so running it while a bug was live
  recorded the breakage as correct — permanently. It now runs the response
  controls first and REFUSES if any fail, since a relational control failing
  means an output has stopped tracking its input and there is nothing
  legitimate to re-pin. `--force` overrides for a verified intentional change.
- **Auto-gate proposals were fit on the display subsample, so they changed on
  every app restart.** All three methods called `_get_df` with its default
  `downsample=True`, which caps the frame at the SMALLEST loaded sample's size
  and draws it with `random_state = hash((name, x, y, cap))`. Python randomises
  `str` hashing per process, so the same file yielded a different gate each
  launch — measured seeds for one identical expression across three processes:
  1618484138 / 2221425230 / 432000015 (stable only under `PYTHONHASHSEED=0`).
  Worse, loading a small compensation control alongside a 500k-event sample
  collapsed the cap to the control's size, fitting the big sample on ~1% of its
  events; `auto_singlet_gate`'s `frac_kept` / `ratio_cv`, which drive the
  clean-vs-REVIEW verdict, described that subsample rather than the sample.
  All three now fit on the full frame — `gmm_ellipse_gates` already does its
  own seeded 20k draw, and the other two are cheap O(n) statistics that are
  more accurate on complete data.
- **A cross-instance move could delete samples the destination never took.**
  Pasting a staged move wrote the `<move_id>.done` completion marker the moment
  the FCS loads were *queued*, and the source treats that marker as authority
  to delete its copies. Any path the destination skipped or failed to load
  still cost the source the sample AND its gate tree, while the destination
  applied nothing. The common trigger was benign: sending a sample to a window
  that already had that `.fcs` open, which the loader skips as "already
  loaded" — and the skip notice was itself overwritten by "Pulling N
  sample(s)", so the move looked successful. The marker is now written only
  once every accepted path has landed and lists the PATHS actually taken
  (names are per-instance; collision disambiguation renames them per window);
  the source removes only those, reports what it kept, and treats an
  unreadable marker as "took nothing" rather than deleting on ambiguous
  evidence. Samples already open at the destination are left in place and
  named in the status line.
- **A non-finite value no longer becomes a real, very negative measurement.**
  The biexponential backends map every non-finite input to the BOTTOM of the
  scale (-1.0) — `NaN`, `+inf` and `-inf` alike. That is silent corruption
  twice over: a saturated reading is rendered and gated as the DIMMEST event in
  the sample, and, worse, a `NaN` becomes a *finite* coordinate, which defeats
  the `dropna` that protects the plot and the gate masks — so the event goes on
  to count as a real measurement in every population, median and frequency.
  `asinh` always propagated `NaN` correctly, so the behaviour also differed by
  transform. `logicle` and `hyperlog` now match it. Finite values are
  bit-identical, and the golden baseline is unchanged.
- **A non-dict session file no longer crashes startup.** The resume read was
  guarded, but the `len(data.get('samples', []))` immediately after it was not
  — so a file whose JSON top level is an array, string or number parsed fine
  and then raised an uncaught `AttributeError` while the editor was still
  starting. Latent (nothing in the tree writes such a file), but
  `_find_resumable_session` appends the legacy `last_session.flowsession`
  unconditionally, which is how a foreign-format file would arrive.
- **A refused resume no longer leaves the session directory pointing at it.**
  `_session_dir` / `_session_data_dir` were assigned *before* the schema check,
  so an autosave rejected as "written by a newer OpenFlo" left both addressing
  the rejected file. They are now set only after the session is accepted.
- **`~/.openflo/transfer` is pruned.** A `<move_id>.done` marker is normally
  consumed by the source instance, but not when that instance has exited or
  cancelled the move — and nothing ever removed the leftovers, so they
  accumulated for the life of the install. Now pruned after a day, mirroring
  `_prune_autosaves`. Zero-byte files, so this is file-count hygiene rather
  than space.
- **The FMO gating dialog states its precondition instead of raising.** Opened
  without an active sample it did `editor._samples[None]` and died with a bare
  `KeyError: None` from its constructor. The launcher already refuses in that
  case, so this was defence in depth rather than a live path — found by a new
  sweep that drives every dialog in a nearly-empty editor, which is where the
  other two dialog crashers this cycle also lived.
- **One bad event no longer destroys a whole sample's spectral unmixing.**
  `unmix` solves every event in a single least-squares factorisation, so a
  single non-finite detector reading contaminated the entire solution: one
  `inf` event turned **all** events' abundances into NaN. (A `NaN` event
  happened to stay contained — an accident of how the SVD propagates, not a
  guarantee.) Non-finite events are now held out and returned as NaN, the
  remaining events solve exactly, and the count is logged. v2.2.3 hardened the
  reference spectra against non-finite values; this is the matching guard on
  the event data, which was overlooked. Non-finite reference spectra now also
  raise a clear error instead of numpy's opaque "SVD did not converge".
- **`.h5ad` export was completely broken and nothing caught it.** Writing an
  AnnData file raised `RuntimeError: allow_write_nullable_strings is False`
  before producing anything: pandas 3.x backs string columns with
  `StringArray`, and anndata >= 0.11 refuses to write those without an opt-in —
  so the export failed on the observation index alone. Every use of Sample QC →
  "Export AnnData (.h5ad)…" and of `openflo.write_h5ad` was affected. String
  columns and indices are now coerced to plain object dtype, which is the
  representation anndata has always written and does not depend on a global
  setting or an anndata version. The gap was structural: `to_anndata` was
  tested in memory while the file write had no coverage at all, so a value that
  serialised correctly and one that could not be serialised looked identical.
  There is now a real round-trip test — write a file, read it back with
  anndata, and check the matrix, sample labels, cluster columns, marker names
  and recorded `dropped_markers` all survive.
- **An unreadable audit entry no longer vanishes from the Methods paragraph.**
  `methods_paragraph` builds text meant to be pasted into a manuscript, and it
  silently skipped any audit entry that was not a record (and silently replaced
  malformed `details` with an empty one). The result was a step the user
  actually performed being absent from their published description of what they
  did, with nothing saying so. The drop still happens — a corrupt record holds
  nothing to recover — but it is now reported inside the paragraph itself,
  where it cannot be published without being noticed. Clean trails produce
  clean prose, unchanged.
- **`_normalise_groups` is now idempotent.** Normalising an already-normalised
  group silently discarded per-sample FMO overrides: the first pass flattens
  `[{'name': 'd', 'fmo_set': 'X'}, 'e']` to `['d', 'e']` and records the
  override in `sample_fmo`, and a second pass — seeing plain strings —
  overwrote that map with the group default. The sample would then be gated
  against the WRONG FMO control, silently. No shipped path normalised twice, so
  this was latent; but three call sites carry a comment telling the next
  developer to "normalise first" (the fix for a different bug in the same
  area), which actively invites a fourth. Overrides now survive a repeat pass,
  while the group default still reaches samples that lack one.
- **Auto-gate now fits on the population it attaches to.** In Display=filter
  mode `apply_gates_var` is set, so the frame `_get_df` returns is the union of
  every ENABLED gate's chain — while `_add_gate` parents the result on the
  SELECTED row, which is `None` (root) when a sample row is selected. Filtering
  down to lymphocytes and running auto-gate therefore fit ellipses on
  lymphocytes and attached them at root, where they also captured monocytes and
  debris, with nothing reporting that the fit domain differed from the applied
  domain. Auto-gate resolves the destination parent once and fits on exactly
  that population. `_get_df` gained an explicit `gate_parent` argument for
  callers that need a specific population rather than "what is on screen".
- **A failed autosave on exit is now reported instead of vanishing.** `_on_close`
  detached the in-app console's log sinks and *then* wrote the autosave,
  reporting failure with a `print()` into a sink nothing could receive, moments
  before `destroy()`. Disk full at exit meant the session was lost, the next
  launch had nothing to resume, and no message ever reached the user. The
  autosave now runs before the sinks are detached and raises a dialog on
  failure — the last moment the state still exists. The sidecar-failure flag
  that `File → Save session` already warns about is honoured here too, so an
  autosave that silently degraded to raw-FCS-only (losing clusters, embeddings
  and FMO gates on resume) now says which samples were affected.
- **A second Send no longer strands the first batch's move flags.** Staging a
  new move overwrote `_pending_move` without clearing the previous one, and
  `_mark_pending_move` only ADDS to the flagged set while both clearing paths
  clear the *new* batch's names — so the first batch's rows kept the ✄
  pending-move indicator for the rest of the session, with two 700 ms poll
  loops running in parallel. A new Send now supersedes the old one properly and
  cancels its poll.
- **A gate replicated to other samples now measures the same population.**
  With "-> all shown" on (the default), `_add_gate_multi` forced every replica
  to `parent_id = None` while the active sample's copy kept the selected
  parent. So with a parent gate selected, sample A got `Singlets` nested under
  `Lymphocytes` and samples B..N got `Singlets` at ROOT — one gate name
  measuring a different population per sample, which silently invalidates the
  cross-sample frequency comparison the fan-out exists to enable. Replicas are
  re-parented by population PATH (ids are per-sample and meaningless on a
  target); a sample that genuinely lacks that population still gets a root
  gate, but is now named in the status line instead of being quietly wrong.
- **Auto-gate provenance recorded only the active sample** while the proposal
  was applied to every displayed one; the audit entry now carries the full
  applied-to list.
- **FlowJo-comparison sweeps share one gate-mask cache.** `compare_wsp` walks
  every population in a workspace against the same sample, each re-evaluating
  its whole ancestor chain — the same redundancy already fixed in
  `population_stats` and `_get_df`.
- **Sample QC's `_xy` was assigned only in `_compute`**, after `_D`, so an
  exception between them left `_D` set and `_xy` missing while `_draw` read
  both — the same class as the `ui_voltage._chan_lookup` landmine. Initialised
  at construction and guarded in `_draw`.
- **Sample QC crashed when opened with nothing selected.** `_markers()` reads
  `names[0]` and both of its callers invoked it *before* their own length
  check, so an empty selection raised an unguarded `IndexError` inside an
  `after()` callback — swallowed by Tk, leaving the window blank with no error.
- **Voltage dialog's `_chan_lookup`** was only assigned inside
  `_populate_channels`, which returns early when the first FCS is unreadable;
  `_selected_channel()` reads it and was safe only by call order. Now
  initialised at construction.

### Changed
- **Population statistics are 5-7x faster on real gating hierarchies.**
  `cumulative_gate_mask` gained opt-in memoisation, and `population_stats` now
  shares one cache across the collection pass, so a gate reuses its parent's
  cumulative mask instead of re-walking and re-evaluating the whole ancestor
  chain. This matters because a polygon gate costs ~250x a threshold gate
  (`Path.contains_points` over every event) and real hierarchies are
  polygon-based: over 200k events a 32-gate panel drops from 1.82 s to 0.36 s
  and a 60-gate panel from 4.72 s to 0.67 s. Masks are unchanged — verified
  identical for nested trees, cycles, missing parents and injected overrides.
  Callers that omit `cache` keep the previous allocate-fresh behaviour exactly.
- **Dragging a 1-D gate no longer rebuilds the gate tree on every mousemove.**
  The line-gate drag and the histogram slider both rebuilt the whole
  samples-and-gates tree per tick. That rebuild is O(total rows) across every
  *loaded FCS file*, not just the gate being dragged — about 8 ms for a
  20-file workspace with 30 gates each (621 rows), which at drag rate is
  roughly half of wall-clock spent rebuilding a tree nobody was looking at.
  Both now refresh once at end-of-drag, which is what every other drag kind
  already did (and what the code's own comment said it did). The gate itself
  still updates every tick, so the plot tracks the cursor as before.
- **Replotting is ~23% faster on a multi-file workspace.** `_get_df` OR-ed the
  cumulative mask of every enabled gate, each re-walking and re-evaluating its
  whole ancestor chain; it now shares one call-local cache. Profiling an 8-file
  x 50k-event x 12-gate workspace, `_replot()` drops from 1034 ms to 797 ms and
  gate-mask time halves. (Profiling also showed matplotlib's `tight_layout` and
  `loc='best'` legend placement dominate what remains — see the note in
  DESIGN_NOTES rather than a code change, since legend position is a visual
  decision.)
- **New preference: legend position** (Preferences -> Appearance), and with it
  a ~1.9x faster replot by default. matplotlib's automatic (`loc='best'`)
  placement tests candidate corners against EVERY plotted point, so it costs
  ~1.1 s on 8 samples x 50k events — and it ran on every replot. Three modes:
  *Automatic (reuse position)* — the new default — solves the placement once
  per plot shape, remembers where it landed in axes coordinates and reuses it
  until the axes or sample set change; *Automatic (recompute each time)* — the
  previous behaviour; and *Always top-right* — cheapest, but can sit on top of
  data. Measured on an 8-file x 50k-event x 12-gate workspace: 808 ms per
  replot recomputing, 435 ms reusing, 440 ms fixed — so the default now costs
  what a fixed corner costs while keeping the placement that automatic
  mode chose.
- `make_compensation_controls` accepts a `leaks` mapping so the planted
  spillover can be varied (or removed entirely) rather than being fixed.
- `immunophenotyping_sample(return_labels=True)` additionally returns the TRUE
  per-event population, so a clustering result can be *scored* rather than
  merely counted. The labels ride through the existing shuffle as an extra
  column — a row-wise Fisher-Yates cannot observe a column, so the seeded RNG
  stream is untouched and every generator output stays bit-identical (asserted
  by a test, including the `batch_gain` and `fmo` paths). Reading this as a
  ground truth revealed that the golden's `leiden_n = 18` against 6 true
  populations is benign over-clustering, not error: homogeneity is 1.00, so the
  extra clusters are pure sub-clusters that never mix populations.

## [2.3.0] - 2026-09-03

### Added
- **Theme audit harness** (`scripts/theme_audit.py`). Builds the editor under a
  chosen theme on a withdrawn root, walks every widget, combobox popdown and
  figure facecolor, and flags near-white surfaces — so a light-leaking widget is
  caught mechanically rather than by eye. Wired into the test suite as a Midnight
  no-white regression.

### Changed
- **Refreshed GUI chrome ("sleek").** The `light` / `dark` / `midnight` themes
  are restyled to a hand-tuned, dependency-free look: a near-black / off-white
  palette with a cool accent, flat surfaces, hairline borders tied to the
  palette, more generous padding, muted headings and tabs, and accent-on-focus.
  Check and radio indicators are flat and understated. Theme names and the
  Preferences picker are unchanged.
- **Auto-clean now follows the standard gating order.** The doublet FSC-A/FSC-H
  ratio median was computed over *all* events, debris included. When debris
  cleaning is also enabled, the ratio window is now centred on the
  debris-removed (cell-sized) population, matching the conventional hierarchy.
  AND-of-methods semantics are unchanged. **This can shift doublet-gate results
  on runs that enable both methods.**
- **The unclustered / noise bucket is kept and named everywhere.** The `-1`
  sentinel (non-finite-channel events, PhenoGraph outliers, unassignable
  sub-sample rows) previously surfaced as a bare `-1`, as a `C-1` bar label, or
  was dropped outright depending on the path. It is now retained and labelled
  "Unclustered (noise)" — via one shared `pipeline.cluster_label()` used by both
  the pipeline stats and the GUI — across per-sample frequency exports, the
  cluster heatmap, group-vs-group comparisons and the annotate dialog. Frequency
  exports gained a leading `population` label column. Real clusters' counts and
  percentages are unchanged. The imported noise population is drawn in a neutral
  grey so it does not read as a real population.
- **FlowSOM and cell-cycle unassigned buckets** are likewise kept and labelled
  ("Unassigned (noise)"; `NA` for cell cycle) instead of being silently dropped,
  and category populations use friendly names ("FlowSOM metacluster 3") rather
  than the raw storage token ("flowsom_meta 3").
- **Workspace compensation column**: an item with no compensation is flagged
  with "⚠" alone, now clearly distinct from a group's neutral "—" (no override).
- **Prism grouped export** keeps replicates with a missing row/column factor
  under an explicit `(unassigned)` level instead of dropping them from the table.
- **Faster grouped runs.** Preparing a run unit copied every member's full event
  frame just to tag it with its group and sample — N large copies before the
  concatenation's own copy, a multi-second UI freeze on a grouped run. The tags
  are now applied once, after the concatenation. The output is identical and the
  source frames are no longer touched.

### Fixed
- **Exported population `.fcs` files could contain the wrong events.** The
  cumulative-gate walk in the population export swallowed every exception, so a
  gate that failed to evaluate was silently dropped and the exported file held
  the *un-restricted superset* — silent data corruption in a file users take
  downstream. A failed gate now skips that population, and the skip is surfaced
  in the status line.
- **A gate that errored admitted every event.** `_evaluate_gate_on` returned an
  all-True mask on failure, an inflated superset that read as success. It now
  fails closed (all-False), so the population empties visibly. Valid gates and
  the "channel missing → skip" paths are unaffected.
- **A failed per-channel transform left that channel in raw scale** among its
  logicle siblings, so gates and plots compared against raw values. Failures are
  now recorded and logged prominently, listing the affected channels.
- **Preferences could be wiped.** `write_pref` did a read-modify-write, and
  `read_prefs()` returns `{}` on *any* error — so a single transient file lock
  (antivirus, search indexer) persisted a one-key file, discarding every other
  setting. A read error now aborts the write instead of clobbering; only a
  missing or corrupt file resets. Writes are atomic.
- **Sessions are written atomically.** A mid-write failure previously truncated
  the existing good session or autosave.
- **Session sidecar failures were invisible.** A processed-data sidecar write
  failure was printed to stdout while the save reported clean success — the
  sample then silently reloaded from raw FCS with its clusters, UMAP and FMO
  gates gone. The save now warns and names the samples that lost computed
  results.
- **Session display state was lost on a slow resume.** The restore was a single
  600 ms one-shot that cleared unconditionally, so any sample finishing later
  kept its default (unchecked) plot state and lost its saved axis. It now
  re-applies while samples are still loading.
- **`PI3K` was mis-detected as the PI DNA stain.** The `pi` token boundary
  allowed an adjacent digit, so a PI3K signalling channel was auto-selected as
  the DNA channel.
- **CLI `--gates` threshold overrides were silently dropped** for any group with
  an empty FMO set — that is, every by-day auto-group — while `--export-wsp`
  still recorded them, so the two paths disagreed. Overrides now apply to every
  sample. Malformed or incomplete gate dicts are reported rather than discarded
  in silence.
- **CLI `--gates` help documented a form the parser rejects.** Copying the
  documented `{"FL1-A":0.5}` example ran the analysis **ungated**; the help now
  shows the accepted JSON-list form.
- **`--export-wsp` resolved zero samples** for a comma-string or per-sample-dict
  `samples` spec (it iterated the string or dict). It now normalises groups
  first, honours each group's `trial_dir` so by-day filename collisions pick the
  right day's FCS, and allocates gate ids in two passes so a child-before-parent
  gate nests correctly instead of re-rooting. The panel probe had the same
  un-normalised-groups bug and silently dropped the panel.
- **Compliance records verified as valid when a signed file was deleted** — the
  missing file was dropped from the checked set, and `all([])` is `True`. The
  check is now fail-closed.
- **KDE density crashed** on a single-event or constant-channel gate (it had no
  degenerate-input guard); it now falls back to flat density so the scatter still
  draws.
- **t-SNE was silently skipped for 3–5 events** — the perplexity clamp floor of
  5.0 exceeded *n*, so the call still raised.
- **Stale grouping in the frequency dialog.** The Group-by combo, Tokens entry
  and Parametric checkbox did not trigger a rebuild, so "Diff. abundance…" and
  "Compare all…" could run the GLM on the previous grouping while the UI showed a
  new one.
- **All-NaN channels produced garbage p-values** presented as valid in group
  stats; non-finite values are now filtered before the per-group median.
- **A clustering worker could be read mid-write.** The plot redraw could observe
  sample DataFrames while a clustering or embedding worker mutated them off the
  Tk thread (transient `KeyError` / torn read); the redraw now defers until the
  run completes.
- **Undo could not revert a gate toggle.** Toggling a gate or auto-clean method's
  enabled checkbox changes real gating output but took no undo snapshot.
- **A 1-D gate re-commit silently re-enabled a disabled gate** or dropped its
  name — the replace path preserved only the colour, not the enabled/name/open
  state.
- **FlowJo comparison could read as valid on uncompensated data.** A
  compensation failure left every gate evaluated against uncompensated events
  with no per-row flag; rows now carry an explicit "uncompensated" error.
- **Sample-distance MDS collapsed onto the origin.** An undefined pair (no shared
  usable markers) scored 0.0, which reads as "identical"; it is now `NaN`, and
  the embedding places those samples at the edge while still returning finite
  coordinates.
- **AnnData and distance-matrix exports** use the shared-marker intersection
  consistently (heterogeneous samples no longer raise), record which markers were
  omitted (in `adata.uns['dropped_markers']`) instead of silently shrinking the
  panel, and add a labelled sibling `obs` column alongside the raw integer id.
- **Cross-platform paths and encoding.** Session `rel_path` and `processed_csv`
  are stored forward-slash and normalised on read, so a Windows-authored
  `.flowsession` relinks its FCS on Linux and macOS; the voltage-titration CSV is
  opened as UTF-8 (it was the only text `open()` without it, giving cp1252
  mojibake on non-ASCII channel names); the watch-folder seen-set is keyed on the
  exact filename, so two case-distinct files no longer collapse on Linux.
- **A legacy workspace with deletion gaps could overwrite an existing item** —
  the `_mseq` / `_gseq` fallback resumed from the item *count* rather than the
  maximum id suffix, re-minting a live id.
- **Frequency and heatmap exports were hardcoded to the `cluster` column**, so
  Leiden and FlowSOM label columns got no noise-labelled export; both now take a
  `label_col` (the default preserves the previous behaviour).
- **Smaller dialog and export guards**: Log scale with Min ≤ 0 is rejected
  instead of producing an empty axis; the FMO percentile is validated in [0, 100]
  up front (out of range previously surfaced as a misleading "nothing added");
  quadrant counts guard an empty frame (`ZeroDivisionError`); a 0.0 annotation
  score with a non-positive threshold no longer raises `KeyError`; a zero-drop
  gate no longer shows a "drops 0" suffix; non-separable voltage SI/rCV render
  `n/a` rather than a bare `nan` in both stdout and the CSV; `write_fcs` logs a
  count of the non-finite cells it zeroed; and a group comparison that produced
  no rows now says so instead of writing nothing silently.
- **Theming completeness.** About 25 hint, status and caption labels moved from
  hardcoded greys to a palette-tracked `Muted.TLabel` token (dark greys were
  invisible on the dark panel); free matplotlib artists that the figure theming
  cannot reach — significance brackets, empty-state text, FlowSOM spokes, and the
  gating-tree diagram's connectors and node labels — now take theme-correct ink;
  Treeview bad/warn row tints are theme-matched (previously an unreadable light
  band under Midnight); a colourless gate row no longer renders black-on-dark;
  and the populations context menu, the voltage dialog's initial paint and the
  progress-bar trough no longer leak light. A live theme switch now re-themes
  already-open dialogs instead of leaving them on the old palette.
- **Space utilisation.** The frequency summary gained a vertical scrollbar — long
  multi-group / BH-pairwise output was previously truncated invisibly in a fixed
  six-line box — and the compensation spillover matrix stretches to the canvas
  width instead of jamming into the top-left corner.
- **A closed tool window retained its figure and cached DataFrame** until it was
  reopened; the registry slot is now released on destroy.
- **A long-lived log-drain timer** on a destroyed window could reschedule itself
  forever (a latent leak).
- Corrected 14 docstrings and comments that contradicted the code — including
  `gate_to_mask`'s missing-channel behaviour (all-True for geometric gates,
  all-False for cluster and category gates), `WspWriter`'s round-trip scope (only
  boolean is out of scope), the compensation editor's four-step auto-import order
  and non-modal behaviour, `multi_group_test`'s Friedman truncation, and
  `_sample_group_label`'s longest-match token rule.

### Removed
- The unused `tqdm` dependency, which was declared as a core requirement but
  never imported.

### Security
- **FlowJo `.wsp` parsing rejects a DTD or `ENTITY` declaration** before parsing,
  closing the stdlib ElementTree entity-expansion denial of service ("billion
  laughs" / quadratic blowup). No XXE file read was possible, and no new
  dependency was added.
- **Session relink is contained to the session directory.** `processed_csv` is
  always app-generated and relative, so absolute or `..`-escaping values are now
  rejected, closing an arbitrary-file-read vector. `rel_path` still permits
  legitimate cross-directory projects but warns when it resolves outside the
  session tree.

## [2.2.4] - 2026-07-02

### Changed
- **Test-coverage hardening — no runtime changes.** A ~40-test sweep from a
  "looks-tested-but-core-untested" audit now pins the *core behavior* of
  components that previously had only periphery coverage (parse / IO round-trip /
  sign / monotonicity) — the same class of gap that let the 2.2.1
  compensation-transpose bug ship. Newly pinned: FCS per-cell row pairing +
  external-read fallback, gate interval + multi-gate AND masks +
  cumulative/override semantics, density event x/y alignment + KDE-vs-SciPy +
  smoothing floor, spectral autofluorescence + bright-event selection + detector
  ordering, effect-size magnitude, workspace↔FlowJo comparison arithmetic + XML
  gate parsing + inventory walk, clustering purity + subsample assignment +
  non-finite handling, trajectory geodesic property + bin means, CytoNorm
  per-metacluster proportion preservation + QC magnitude, calibration r² + peak
  fallbacks, voltage stats (robust CV, arcsinh split, channel resolution). **No
  source changed; every closure confirmed the existing code correct (zero bugs
  found).** The compensation-transpose shape of bug would now be caught across
  the codebase.

## [2.2.3] - 2026-07-02

### Fixed
- **Defensive robustness hardening (code-review sweep).** A batch of guards that
  turn edge-case crashes / silent-wrong results into graceful handling:
  - Compensation: a singular spillover matrix is skipped with a warning instead
    of raising; compensation-QC rejects non-finite (NaN/inf) matrices; a
    malformed FCS `$SPILL` keyword is reported + ignored rather than silently
    read as "no compensation".
  - Spectral unmixing: non-finite events in a single-stain control no longer
    poison its reference spectrum; a zero-norm spectrum reads self-similarity 1.
  - CytoNorm: clear errors for `n_quantiles < 2` and for a batch missing a
    normalized channel (were cryptic downstream crashes).
  - Session restore: a corrupt per-channel display range is skipped instead of
    aborting the whole load; auto-saved sessions are schema-migrated on resume
    (same as a manual open).
  - FlowJo import: gates on natively-compensated channels (FlowJo's `<FL5-A>`
    bracket form) now match the data instead of selecting everything; the
    region/CLI gate filter evaluates all gate kinds (ellipsoid / cluster /
    category / boolean), not just lines and polygons.
  - Auto-clean / cell-cycle: no more spurious divide-by-zero warnings; the
    cell-cycle width-channel lookup matches lowercase `-w`/`-h` columns.

## [2.2.2] - 2026-07-02

### Fixed
- **Compensation-QC "strong pairs"** now includes spillover exactly at the 0.10
  threshold (a strict comparison previously excluded it).
- **Spectral unmixing condition number** reports `inf` for an underdetermined
  panel (more fluorophores than detectors) instead of a misleadingly-small value.
- **Differential abundance** proportions use each sample's true total event count
  as the library size; nested/overlapping populations previously inflated it and
  understated the displayed percentages.
- **Workspace ↔ FlowJo comparison** no longer collapses populations that share a
  name (e.g. quadrant Q1–Q4, copied gates) — each is compared against its own gate.
- **CytoNorm** models whose batch label contains `|` (e.g. a POSIX path) reload
  correctly instead of failing.
- **Batch run outputs** no longer silently overwrite one another when two run
  units sanitise to the same filename (colliding labels are suffixed); a failed
  subprocess launch no longer leaks a temp directory.
- **Friedman test** no longer suppresses a perfectly-concordant (maximally
  significant) result.
- **Histogram (symlog view)**: bin spacing and the axis scale now share one
  anchor, removing uneven bins.

## [2.2.1] - 2026-07-01

### Fixed
- **Compensation was applying the transposed inverse spillover.** The internal
  apply step computed `data @ inv(M).T` instead of `data @ inv(M)`, which left
  asymmetric spillover uncorrected and corrupted otherwise-clean channels —
  affecting every compensated dataset with a non-symmetric spillover matrix (i.e.
  essentially all real data). **This is a correctness fix: compensated values,
  and everything derived from them (transforms, clustering, gating, exported
  populations), will change — for the better.** Re-run compensation on affected
  analyses; the stored spillover matrix itself is unchanged, so sessions reload
  fine and simply recompute.
- **Differential abundance could report enrichment backwards.** The results table
  labelled the two groups (and the log2FC sign) by sample-load order while the
  GLM fitted them in the count matrix's (alphabetical) column order; the table
  now matches the fitted direction.
- **Histogram highlight mode could crash** (`ValueError`) when highlighting two or
  more gates/samples at once.

## [2.2.0] - 2026-07-01

### Added
- **Reproducible clustering.** PhenoGraph's default Louvain community detection
  is not seed-reproducible (its community binary is time-seeded), so cluster
  labels could differ run-to-run. A new opt-in **Reproducible** mode routes
  PhenoGraph to its seeded Leiden backend so a re-run gives identical clusters —
  available in the Cluster dialog, the Pipeline Workspace Run bar, and the CLI
  (`--reproducible`). Off by default, so default Louvain results are unchanged;
  Leiden, FlowSOM, and all embeddings were already deterministic.

### Fixed
- **FlowJo import — max-only 1-D gates are no longer dropped.** A `RectangleGate`
  with only an upper bound (`x < hi`, no min) was silently discarded and its
  child populations re-parented to the grandparent, quietly loosening every
  descendant; it now imports as a bounded interval, keeping the constraint.
- **Quadrant gates tile the plane.** Events landing exactly on a divider (e.g. a
  value at 0 on an arcsinh axis) fell into no quadrant; the four quadrants are
  now a true partition.
- **Gate editor — invisible handles are no longer grabbable.** In histogram mode
  (or for a degenerate polygon) a 2-D gate's hidden handles could be dragged,
  silently corrupting its bounds; hit-testing is now tied to what's actually
  drawn. Quadrant shift-click-add also honors compound modifiers (e.g. Ctrl+Shift).
- **Auto-clean — freezing a valley-mode debris gate keeps granulocytes.** Freezing
  or copying it collapsed the 2-D FSC×SSC rescue into a 1-D floor, dropping
  low-FSC/high-SSC granulocytes; it now pins both thresholds and reproduces the
  full 2-D cut identically across samples.
- **Autosave no longer leaks disk.** Orphaned autosave `_data` sidecar folders
  (processed event-table CSVs) were never pruned; they are now removed alongside
  their session file.
- **Batch runs report empty clustering as a failure.** A FlowSOM/Leiden run below
  its event floor produced no labels yet was reported as a successful 0-cluster
  run; it is now surfaced as an error.
- **Loader no longer grows `sys.path`.** Each FCS load prepended a duplicate path
  entry from the worker threads; the redundant insert was removed.

## [2.1.0] - 2026-07-01

### Added
- **Portable session relink.** Saved sessions now record each sample's file
  basename and a path relative to the session file, so a project that's been
  moved, copied, or opened on another machine re-finds its raw FCS once it sits
  beside the `.flowsession` — resolving stored absolute path → session-relative
  path → basename in the session folder. Additive to the session format (older
  sessions keep opening; the fields live inside each sample entry).
- **Choose clustering markers.** The Cluster dialog now has a marker picker that
  restricts PhenoGraph / Leiden / FlowSOM to a chosen subset of fluorochrome
  channels; leaving all selected keeps the previous "all markers" behaviour.
- **Cell-cycle gating controls.** The cell-cycle dialog exposes the doublet-cut
  strength (`k`) and the singlet-tolerance window, which were previously fixed.

### Changed
- **Tighter self-test reproducibility contract.** The golden self-test
  tolerances were tightened to match each metric's real reproducibility — the
  bit-exact metrics (auto-clean debris/doublets and the compensation spill) to
  exact, and MESF calibration slope/R² to 1e-3 — so behavioural drift is caught
  far sooner. Desktop and web baselines are kept in lockstep. Platform-variable
  metrics (viability, Leiden count) intentionally stay loose.

## [2.0.1] - 2026-07-01

### Fixed
- **Compensated samples now reattach correctly on session reopen.** A sample
  that was compensated but not clustered/embedded wasn't persisted to the
  processed-data sidecar, so reopening a session reloaded the raw (uncompensated)
  FCS and any gate/population drawn in compensated space selected the wrong
  events. Compensated samples are now persisted like any other computed result.

## [2.0.0] - 2026-06-30

### Added
- **Vendor-portable GPU acceleration (PyTorch backend).** The opt-in load-math
  acceleration (compensation matmul, logicle LUT interp, arcsinh) now runs on a
  PyTorch backend alongside CuPy, reaching **AMD (ROCm), Intel (XPU), Apple
  (MPS), and any Direct3D-12 GPU on Windows via DirectML** — not just NVIDIA.
  Backend preference `auto|cupy|torch|off` (env `OPENFLO_GPU_BACKEND`);
  Preferences shows the detected device. Extras: `[gpu-torch]`, `[gpu-dml]`.
  Still OFF by default with the exact numpy fallback, so the golden baseline is
  unchanged.
- **RAPIDS 26.06 GPU-clustering image.** `docker/Dockerfile.rapids` moves to the
  RAPIDS 26.06 base, which ships numpy 2.4.6 (our exact pin); cuDF/cuML/cuGraph
  import, `leidenalg==0.11.0` keeps Leiden golden-exact, golden 7/7 in-container.
  pandas 3.0.3 remains an upstream cuDF wall (documented in `docs/RAPIDS_SHIM.md`).
- **Configurable loader concurrency + priority.** The background file-load pool
  now sizes itself from your CPU & RAM (instead of a fixed 2), with an override
  in **Edit ▸ Preferences ▸ Performance** (“Concurrent file loaders”, Auto or
  1–8, persisted). The pool is a priority queue: the active / first-rendered
  sample loads first so its plot appears soonest, and loader threads run at
  lower OS priority so a big batch doesn't starve the UI.

### Changed
- **Loading feedback now covers session resume, not just Add-FCS.** Reopening a
  session paints a muted “⏳ name” row for *every* sample up front (grouped by
  trial) before any file is read, so a large session fills the tree immediately
  instead of looking frozen. Processed samples (workspace results with
  clusters/UMAP) now load on the same background pool as raw FCS — the window
  stays responsive even with large sidecars — each row swapping to its real
  entry as it lands. Still-loading rows prefer the trial recorded in the session.

### Fixed
- **Auto-clean now applies to every selected sample**, not just the
  active/last-selected one.
- **Toggling an auto-clean gate/method refreshes the cleaned-out-events overlay**
  — previously, in “all” display mode it only redrew gate lines, leaving the red
  removed-events dots stale.
- **Right-click menu rendering on dark themes** — the context menu is now themed
  (incl. `disabledforeground`), so a greyed-out Paste no longer looks garbled.
- **Auto-clean removal is clearer** — the menu item reads “Remove auto-clean
  gate”, and the debris method row shows its effective cut
  (`[beads]` / `[valley]` / `[beads→valley: no bead file]`) so switching modes
  with no bead file in the run isn't a silent no-op.

## [1.6.0] - 2026-06-25

### Added
- **Help ▸ Run diagnostics…** — an install health check for when something
  behaves oddly or an install looks corrupted. Reports whether core
  dependencies match their pinned versions, which optional engines are present,
  and whether the seeded behavioural self-test still reproduces the golden
  baseline. It runs in a *separate* process, so a genuinely broken install (or a
  native-library crash) is reported instead of taking the editor down. Also
  available standalone for when the GUI won't start: `openflo-doctor`,
  `python -m openflo.diagnostics` (`--json` / `--quick`), or
  `scripts/diagnose.bat` / `scripts/diagnose.sh`.

### Changed
- **Faster startup.** The Pipeline Workspace panel (~100 ms to build) is now
  constructed lazily on first reveal instead of eagerly at window open, so a
  session that never opens it doesn't pay for it.
- **Loading feedback for multi-file / large loads.** Every queued FCS now shows
  as a muted “⏳ name” row in the samples tree *immediately* and stays there
  until that file finishes — previously the placeholders were wiped on the first
  file's load and samples popped in one-by-one, which made a big load look
  stalled. The first sample still renders as soon as it's ready; the rest remain
  visibly “loading” (with the existing N/N progress bar) until each lands.

### Tested
- New `tests/test_editor_mixins.py` guards the editor mixin decomposition:
  every `editor_*` module imports standalone, every `*Mixin` is actually mixed
  into `ViewGateEditorWindow`, no two mixins shadow each other's method names,
  and the `gui` back-compat re-exports stay present. New `tests/test_diagnostics.py`
  covers the health check.

## [1.5.0] - 2026-06-25

### Changed
- **Internal: `ViewGateEditorWindow` fully decomposed into mixins (no behaviour
  change).** The remaining ~190 editor methods moved out of `gui.py` into 24
  focused `editor_*` mixin modules (analysis, tools, autoclean, autogate,
  clipboard, update, figure, slider, template, drag-drop, chrome, gate-tools,
  compute, stats, populations, load-pool, downsample, mode, grouping, channels,
  lifecycle, audit; plot renderers folded into `PlotMixin`, undo checkpoints
  into `UndoMixin`). All subclass the shared `editor_base.EditorMixin`. `gui.py`
  is now ~1.8k lines (was ~7.4k): the constructor, two class-attribute
  classmethods, and tooltip glue. `messagebox`/`filedialog`/`_LOAD_POOL_SIZE`
  are re-exported from `gui` for back-compat. Pyright 0 errors, ruff clean, full
  suite green (745 passed), golden baseline 7/7.

## [1.4.5] - 2026-06-25

### Changed
- **Internal: editor decomposition continues (no behaviour change).** The
  log/console pane and the Help-menu dialogs moved out of `ViewGateEditorWindow`
  into `editor_console` / `editor_help` mixins. (Further editor mixins in
  progress.)

## [1.4.4] - 2026-06-25

### Changed
- **Internal: `gui.py` decomposed (no behaviour change).** The ~16k-line GUI
  monolith was reduced ~26% by extracting pure logic and self-contained
  windows into focused modules: `ui_logic`, `gating`, `tree_ids`, `plotmath`,
  `density`, `scales`, `paths` (pure, headless-tested), `prefs` + `theme`
  (shared palette/figure/prefs helpers), and ~24 `ui_*.py` dialog/window
  modules. Dialog modules now depend on the small shared modules rather than
  importing the whole GUI — faster imports, cleaner dependency graph. Pinned
  ruff/pyright so local and CI lint identically.

### Fixed
- Voltage-optimization dialog rendered a white plot on first open under the
  Midnight theme (now themed at build time).
- Compensation-matrix values were near-illegible on Midnight (theme-aware
  cell colours; zeros muted, used values carry the header colour).

## [1.4.3] - 2026-06-25

### Fixed
- **Help → Environment no longer freezes the UI.** The engine probe used to
  *import* each backend (umap/phate/… are slow to import) on the Tk thread; it
  now checks presence with `find_spec` and reads versions from metadata — no
  heavy import. Git SHA for the provenance stamp is cached too.
- **Pop-up figures honour the Midnight theme.** Voltage, Trajectory, and the
  other analysis dialogs rendered a white plot under the dark Midnight theme;
  dark pop-ups now follow either the "Dark figures in pop-ups" toggle *or* the
  Midnight theme.
- **Display modes greyed out without real gates.** "Highlight gated" / "Filter
  to gated" are disabled (and a stale selection falls back to "All events")
  when the active sample has no positive gates, so they can't keep drawing
  gates that were deleted. Auto-clean gates don't count as real gates.

### Added
- **Help → Environment** — lists which analysis engines (FlowIO, UMAP,
  PhenoGraph, Leiden, TriMap, PaCMAP, PHATE, AnnData, drag-and-drop, …) are
  installed, with version and a copy-paste `pip install 'openflo[extra]'` hint
  for anything missing — so a greyed-out method or skipped run is explained.
- **Provenance footer on exported figures** — every saved figure carries a
  subtle `OpenFlo <version> (<git sha>)` stamp for reproducible, paper-ready
  output. Toggle in Edit → Preferences → Export.

## [1.4.2] - 2026-06-24

### Added
- **Session format versioning + auto-migration.** `.flowsession` files now
  carry a schema version; opening an older one auto-upgrades it (with a status
  note), and one written by a newer OpenFlo is refused rather than mis-read.
  New **File → Upgrade saved session…** and a headless
  `scripts/migrate_session.py` upgrade files without opening them.
- **Save-format continuity test** (`tests/test_session_continuity.py`) locks
  the session schema (keys + version) against `openflo.session_format`, so a
  downstream-visible format change fails the suite until it's made
  intentional: bump the version, add a migration, and note it here.
- **Newer-version alerts for workspaces & recipes.** Saved workspaces and run
  recipes now record the OpenFlo version that wrote them; loading one produced
  by a newer build (newer schema or newer app version) warns that some
  features may not load and suggests updating OpenFlo (Help → Check for
  updates…).

## [1.4.1] - 2026-06-24

### Added
- **Keyboard shortcuts across the gating loop** — `Ctrl+F` find,
  `Ctrl+0` reset view, `Ctrl++`/`Ctrl+-` zoom, `F5` replot, `Esc` cancel zoom
  tool, `Ctrl+1/2/3` display mode (all / highlight / filter), `Ctrl+,`
  Preferences, `Ctrl+Shift+S` save plot image, `F9` Pipeline Workspace,
  `` Ctrl+` `` log/console, `Ctrl+T` Statistics. Menu accelerators and the
  Help → Keyboard shortcuts reference updated to match.
- **Swap X↔Y axes** — a `⇄` button between the axis pickers; each axis keeps
  its own scale/range.
- **Selected-gate readout** — selecting a gate shows its event count and
  **% of parent** (% of all events for a root gate) in the status bar;
  selecting a sample shows its total event count.
- **Type-to-filter channel pickers** — the X / Y / Color combos narrow as you
  type and snap to the matching channel on commit (helps with large panels).
- **First-run empty state** — the empty canvas offers clickable starting
  points (Add FCS / Load example / Open session) and a drag-and-drop hint.

### Fixed
- **Clear gate** now hints "Ctrl+Z to undo" in the status bar.

## [1.4.0] - 2026-06-24

### Added
- **Pipeline Workspace v2** — batch co-embedded clustering over groups of
  samples, now with:
  - **Clustering method** dropdown (PhenoGraph / Leiden / FlowSOM) with a
    **Leiden resolution** control and FlowSOM meta-cluster count.
  - **Full embedding set** — UMAP / t-SNE / PHATE / TriMap / PaCMAP, run
    together or selectively, with optional concatenation across the group.
  - **Save / Load recipe** — persist a run configuration as JSON and reload it.
  - **Import results as populations** — load a processed run's events CSV back
    into the editor as a sample.
  - **Batch over folder** — run the active recipe across every FCS in a folder.
  - **Marker picker** and **per-group parameter overrides**.
  - **Watch folder** — auto-load new FCS files as they appear.
- **CLI clustering parity** — `--cluster-method`, `--resolution`,
  `--n-metaclusters` for Leiden / FlowSOM / PhenoGraph runs.

### Changed
- **UI polish** — toolbar buttons stack into two rows (no overflow on wide
  screens), shortened the workspace tree's sample/population column, renamed
  the plot-controls **Workspace** button to **Pipeline**, and re-laid-out the
  group-parameters dialog on a clean grid.

### Fixed
- Right-click menu **Paste** label rendered garbled on dark menus (themed
  `disabledForeground`).
- Interior pane-resize lag — the matplotlib canvas no longer re-rasters on
  every pixel of a sash drag; it freezes during the drag and does one clean
  replot on release.
- Dragging a pane no longer exposes a white strip — the canvas backing matches
  the chrome background.

## [1.3.0] - 2026-06-24

### Added
- **Backend workflows surfaced in the GUI**
  - **Voltage optimization** (Tools) — PMT / stain-index titration with
    per-channel recommendations.
  - **Compare FlowJo workspace** (Tools) — re-apply a `.wsp` and compare gate
    counts vs FlowJo, with CSV export.
  - **Generate dataset** (File) — synthetic datasets (PBMC / differentiation /
    cell-cycle / spectral / beads), loaded in-app.
  - **Quick preview** (File) — raw single-sample density-scatter QC.
  - **FCS inspector** (Tools) — raw channels / keywords / spillover viewer.
- **Plot navigation** — Zoom-to tool (drag a rectangle; greys the gating
  tools while active), centered ⌂/⛶/+/- bar, middle-drag pan, wheel zoom.
- **Dark figures in pop-ups** (View) — preview + export of every analysis
  figure window on a dark background; plus a **Midnight** dark-plot theme and a
  **New windows open at** corner toggle.
- **Flow-cytometry tools**
  - **Singlet gate** (Edit → Add singlet gate) — FSC-A vs FSC-H singlet
    polygon from the robust height/area band.
  - **FMO gating** (Edit → FMO gating…) — map markers to FMO controls; places
    threshold gates at the FMO percentile.
  - **Compensation QC** (Tools → Compensation QC…) — spillover heatmap +
    metrics for the active sample's matrix.
  - **Absolute counts** (Tools → Absolute counts…) — counting-bead cells/µL.
  - **Gating-tree diagram** (Tools → Gating tree diagram…).
  - **Embedding comparison** (Analyze → Compare embeddings…) — UMAP / t-SNE /
    PHATE side by side.
- **Research / stats**
  - **Group comparison** (Analyze → Group comparison…) — Kruskal-Wallis +
    pairwise Mann-Whitney (BH) + Cliff's δ across trial groups.
  - **Methods & provenance** (Analyze → Methods & provenance…) — a paper-ready
    methods paragraph (from the audit trail + citations) and a reproducibility
    run manifest.
  - **Export populations as FCS** (Tools → Export populations (FCS)…) — each
    gated population to its own FCS 3.1 file.
- **App**
  - **Preferences** dialog (Edit → Preferences…); **Documentation** and
    **Keyboard shortcuts** in Help.
  - **Plot pan/zoom** — middle-drag pans, scroll-wheel zooms (left-click stays
    gating); View → Reset plot view.
  - **Find box** above the sample/gate tree; **periodic autosave** (5 min).

## [1.2.4] - 2026-06-24

### Added
- **File → Load example dataset** — generates and loads a small synthetic
  PBMC dataset (2 groups × 2 donors), so OpenFlo can be tried with no FCS
  files of your own.
- **File → Save plot as image…** — export the current plot directly to
  PNG / SVG / PDF (white background, 300 dpi).

## [1.2.3] - 2026-06-24

### Added
- **Global error handling.** Unhandled UI errors now flag the status bar and
  auto-reveal the log/console (instead of failing silently). A **tokenised**
  error report (Help → Report a problem…) is written for submission: file
  paths, sample names, usernames and emails are replaced with stable tokens,
  and the token→value key is kept in a separate LOCAL file that is never meant
  to be submitted.
- **Keyboard shortcuts** with menu accelerators: Ctrl+O (open session),
  Ctrl+S (save), Ctrl+E (export .wsp), Ctrl+W (close), Ctrl+Shift+A (add FCS),
  F1 (About).
- **Window size/position** is remembered across launches (validated on-screen).
- **File → Open Recent** — the last sessions you opened or saved.

## [1.2.2] - 2026-06-24

### Added
- **One-step setup scripts** (`setup.bat` / `setup.sh`) that create the `.venv`
  and install OpenFlo + all dependencies; the `openflo-gui` launchers run them
  automatically on first launch if the environment is missing.

### Fixed
- Startup session-restore no longer hard-crashes when the data dependencies
  (FlowIO, etc.) aren't installed — it reports the missing dependency clearly
  and opens an empty session instead of failing the whole window.

## [1.2.1] - 2026-06-24

### Added
- **Light / Dark / Midnight themes** (View → Theme), persisted across
  sessions. Light and Dark keep the scatter/plot light (flow-cytometry norm);
  **Midnight** darkens the plot canvas too — figure, axes, ticks, labels,
  spines, grid, legend and the backgate legend.
- **App icon** — a flow-cytometry density-scatter mark replaces Tk's default
  feather in the title bar / taskbar.
- **Dropdown-menu help** in the status bar (per entry, as you navigate).
- **Resizable, pop-out panels.** Samples & Gates | Plot | Pipeline Workspace
  are draggable panes, and both side panels float into their own window and
  re-dock.
- **Hover tooltips** on the plot controls, gate tools, and action buttons,
  toggleable via View → Show hover tips.
- **Per-population density scaling** for overlays, with a clickable backgate
  legend (on/off · density · colour) that is draggable and collapsible.
- Cell-cycle results group under a collapsed container and persist across
  session save/restore.

### Changed
- **Mode** and **Downsample** are now dropdowns; mode-specific options
  (KDE / contour scatter & outliers / Hist-Y) appear only when relevant, and
  **Max points** is shown and applied only while downsampling is enabled.
- Gate-tree heading expands/collapses all groups; control bars regrouped so
  each section aligns to its column.

### Fixed
- Session results (clusters / UMAP) recover after a dropped processed-data
  sidecar pointer; backgating clustered populations works through the new
  collapsed group containers.
- Downsampling **Off** now truly draws every event (Max points no longer
  silently caps when downsampling is off).
- Refreshed the README/limitations (Auto-gate offers reviewable scored
  proposals; it is not disabled) and added a prominent citation request for
  research use (README banner + About dialog; MIT unchanged). Renamed
  LICENSE → LICENSE.txt so it opens with a double-click.

## [1.1.0] - 2026-06-23

### Added
- **Built-in template library picker (ease-of-use).** The editor's template
  button is now a **Templates ▾** menu that lists every bundled template by its
  friendly name (the `cleanup_*` recipes first) plus your own saved templates —
  apply one in a click, no file navigation. The curated library now ships
  *inside* the package (`openflo/template_library/`, package data) so it's
  available to installed users, not just source checkouts; user-saved templates
  still live in the editor's writable dir and shadow same-named shipped ones.
- **One-click cross-group comparison + volcano plot.** The Frequencies window
  gains a **Compare all…** button that compares *every* population across the
  current grouping in a single pass (instead of stepping through populations one
  at a time), Benjamini-Hochberg-correcting across populations. Results open in a
  new window with a sortable table (per-group means, log2 fold-change, adjusted
  p, stars) beside a **volcano plot** (log2FC vs −log10 adjusted-p, significant
  populations highlighted and labelled), with full-table CSV and figure export.
  New pure `openflo.stats.compare_all_features` (runs `compare_groups` over all
  features, BH across them) and `volcano_data`, both exported. The volcano needs
  the two-group case; with >2 groups the table still shows the omnibus
  Kruskal-Wallis / ANOVA result.
- **End-user self-test + seeded data generator (regression baseline for
  everyone).** Two new console entry points let users — not just contributors —
  reproduce and regression-check behavior on data they don't have to provide:
  `openflo-synth` writes the full seeded synthetic dataset (now including the
  `beads/` size-calibration file), and **`openflo-selftest`** runs that data
  through the core feature paths (auto-clean debris/viability/doublets, Leiden
  clustering, MESF calibration, compensation) and compares each metric to a
  committed golden baseline (`openflo/_golden.json`), printing a PASS/FAIL table
  — so after pulling an update or editing code you can instantly see whether any
  feature's behavior changed (`--update` refreshes the baseline after an
  intended change; `--json` dumps raw metrics). The same golden file backs the
  pytest continuity tests, so the CLI and CI share one source of truth. Tests
  ship in the sdist (`MANIFEST.in`). New `openflo.selftest`.
- **Bead-calibrated debris removal + dead-cell (viability) auto-cleaning.** The
  auto-clean gate's **Debris** method now defaults to an *absolute-size* cut:
  when a size-calibration bead sample is loaded (name contains bead / rainbow /
  calibration), its median FSC-A anchors a µm ruler and events below
  `min_um` (default 4 µm, bead diameter default 8 µm) are dropped
  (`FSC-A ≥ min_um · bead_FSC / bead_um`) — a reproducible absolute-size ruler
  that, with a sub-cell `min_um` (≈4 µm), removes only genuine sub-cellular
  fragments and keeps small real cells (lymphocytes). With no bead file it
  falls back to a **2-D FSC-A × SSC-A scatter gate** matching the standard
  manual debris polygon (debris = low FSC AND low SSC; granular low-FSC/high-SSC
  cells are rescued when they form a separate lobe) — never a 1-D cut that would
  bisect a real population. A new **Dead cells (viability dye)** method
  finds the live/dead stain by name (`find_viability_channel`: Live/Dead,
  Zombie, Ghost, FVS/FVD, 7-AAD, PI, DAPI, …) and drops the high-signal dead
  population at a genuine bimodal valley (`_bimodal_valley`; no-op on an
  all-live, unimodal sample). Right-clicking the Debris or Dead-cells method
  rows switches mode (Beads ↔ Auto valley), sets bead / min size, re-detects
  the bead reference, or pins the viability channel. (FSC-A stays linear and
  the dye is logicle-transformed in the editor, so both cuts are
  scale-correct.) `openflo.pipeline.find_viability_channel`. The synthetic
  dataset gains a `beads/` size-calibration file (single tight 8 µm population
  matched to a real instrument's FSC scale; `openflo.synthetic.size_bead_sample`
  / `make_size_beads`) so bead-mode debris is testable headlessly, plus locked
  continuity reference drops (seeded ≈7 % debris / 8 % dead / 5 % doublets) that
  flag any future change to the cleaning maths. A method that removes **nothing**
  now explains why on its tree row (`autoclean_method_diagnostic`: "no viability
  dye detected", "FSC-A is unimodal — no low-debris mode; load size beads",
  "the high-signal population is the majority — not treated as dead") instead of
  a silent 0-drop. Both the debris valley and the viability split use the strict
  bimodal-valley detector, so a **unimodal** channel is never bisected (a clean
  single population — beads, a comp control, a pre-gated sample — correctly
  yields 0 drops rather than a spurious half-cut).
- **Compliance / sign-off layer (tamper-evident, 21 CFR Part 11-style).** On
  top of the audit trail, the **History** window gains **Sign & export record…**
  and **Verify record…**. Signing builds an integrity *manifest* — SHA-256 of
  every loaded data file plus a hash of the audit trail and the software
  version — and attaches an **electronic signature** (signer, meaning, time)
  bound to that manifest's hash; it writes a signed JSON record + a Markdown
  copy. Verifying re-hashes everything and flags any signature whose content
  changed after signing (data edited, audit altered) — so the record is
  tamper-evident. New pure `openflo.compliance` (`build_manifest`,
  `sign_manifest`, `verify_record`, `record_to_markdown`), exported. (Scope:
  tamper-evidence + attributable sign-off, not access control — it complements,
  not replaces, a controlled-access environment.)
- **Fluorescence calibration to standardized units (MESF / ABC).** A
  **Calibration…** dialog detects the bead-population peaks in a channel
  (k-means on log intensity), takes each peak's assigned MESF/ABC value from
  the bead datasheet, fits `value = slope·MFI + intercept` (with R²), and
  applies it across all samples as a plottable `MESF:<marker>` column — the
  fluorescence sibling of the existing FSC→µm bead-size calibration. New pure
  `openflo.calibration` (`detect_bead_peaks`, `fit_mesf_calibration`,
  `apply_calibration`), exported. The synthetic dataset now includes a
  `calibration/` rainbow-bead FCS + `mesf_peaks.csv`.
- **t-SNE and PHATE embeddings.** The Cluster dialog's UMAP checkbox is now an
  **Embedding** picker — UMAP / t-SNE / TriMap / PaCMAP / PHATE / none. t-SNE
  ships in core deps (scikit-learn; perplexity auto-clamped, subsampled); PHATE
  (diffusion-based, great for continuous / trajectory structure) is an optional
  `embed` extra. New `FlowSample.run_tsne` / `run_phate` write `TSNE1/2` /
  `PHATE1/2`; the view switches to the chosen embedding's axes after clustering
  (only if it produced columns, so an uninstalled backend degrades gracefully).
- **Sample QC (EMD + MDS) and AnnData interop.** A **Sample QC…** window
  computes a pairwise **Earth-Mover's-distance** matrix between the enabled
  samples (mean over markers of the 1-D Wasserstein distance, pooled-SD scaled)
  and an **MDS** embedding — batch effects and outlier samples show up as
  separated points (coloured by trial). Exports the distance matrix, the
  figure, and an **AnnData `.h5ad`** (events × markers, with `sample` + any
  `leiden`/`cluster`/`flowsom_meta`/`pseudotime` columns in `obs`) for the
  scanpy / single-cell Python ecosystem. New pure `openflo.interop`
  (`sample_distance_matrix`, `mds_embed`, `to_anndata`, `write_h5ad`); AnnData
  is an optional `interop` extra (`pip install 'openflo[interop]'`).
- **FlowSOM star-tree visualization.** A **SOM tree…** button draws the iconic
  FlowSOM plot: the SOM nodes laid out on their **minimal spanning tree**, each
  rendered as a **star glyph** of its per-marker prototype profile, coloured by
  metacluster, with node size ∝ event count — plus a reference star (marker →
  spoke) and a metacluster legend. PNG/PDF/SVG export. New pure
  `openflo.pipeline.flowsom_mst` / `flowsom_layout` (scipy MST + igraph layout,
  exported).
- **Rigorous differential abundance (negative-binomial GLM).** A **Diff.
  abundance…** button in the Frequencies window runs a diffcyt-DA-edgeR-style
  test: each population's per-sample counts are modelled with a negative-
  binomial GLM, `log(library size)` as offset (so it accounts for sequencing-
  depth / composition), a shared method-of-moments dispersion (edgeR
  common-dispersion-style, stable with few samples), a Wald test on the group
  coefficient and BH correction — replacing Mann-Whitney-on-fractions for the
  abundance question. Results table (log2FC, per-group %, p, adjusted p, stars)
  with CSV export. New pure `openflo.diffexp.differential_abundance` (scipy
  only — no statsmodels), exported.
- **Automated population annotation (MEM + reference table).** An
  **Annotate…** window turns numeric clusters into biological labels.
  **MEM** (Marker Enrichment Modeling, Diggins 2017) computes a quantitative
  per-marker enrichment score for each cluster vs the rest (capturing both the
  median shift and the IQR change), yielding labels like `CD3+5 CD4+3 CD8-6`.
  A **reference cell-type table** (`CD4 T: CD3+ CD4+ CD8-`, ACDC/Scyan style)
  then assigns each cluster a best-matching name (weighting the defining
  positive markers so a shared negative can't win), written back onto the
  populations and the cluster-label store. Exports the MEM table. New pure
  `openflo.annotate` (`mem_scores`, `mem_label`, `population_states`,
  `parse_signature_table`, `annotate_by_reference`), exported.
- **Synthetic example dataset generator** (`openflo.synthetic` +
  `scripts/make_synthetic_dataset.py`). A generic, regenerable dataset — not
  tied to any one study — that between its sub-datasets exercises every feature:
  a **PBMC immunophenotyping** set (CD3/CD4/CD8/CD19/CD56/CD14 lineages, the
  marquee generic example) for gating / clustering / Leiden / UMAP / frequencies
  / expression / heatmap / report; a **3-batch variant** with a technical gain
  shift for CytoNorm batch correction; **FMO controls**; a **cell-cycle**
  (DNA-content G1/S/G2-M) set; **conventional-compensation** single-stain
  controls with a known spillover matrix + a sibling `compensation.csv`; the
  **differentiation** time-course for trajectory; and **spectral** controls for
  unmixing/QC. Pure (numpy/pandas; FlowIO to write FCS), tested, and gitignored
  output.
- **One-click analysis report (HTML).** An **Analysis report (HTML)…** button
  bundles the whole session into a single, portable, self-contained `.html`
  file (images embedded as base64 data URIs — no sidecar files): metadata
  header, sample & gate summary, the current plot, the population-statistics
  table, a cluster × marker median-expression heatmap (column z-scored, when a
  `leiden` / `cluster` / `flowsom_meta` column exists), and the full provenance
  / audit trail. Opens in the browser on save. New pure `openflo.report`
  (`build_html_report`, `df_to_html_table`, `figure_to_data_uri`), exported.
- **Leiden clustering.** The current field-standard for high-dimensional
  spectral cytometry, alongside the existing Phenograph and FlowSOM. The
  Cluster dialog gains a **Leiden** method with a **resolution** control
  (higher → more, finer clusters); it builds a shared-nearest-neighbour
  (Jaccard) graph — the Phenograph/Seurat construction, so communities track
  real populations — and partitions it with `leidenalg` (RBConfiguration).
  Writes a ``leiden`` column imported as populations; large samples are graph-
  partitioned on a subsample and the rest assigned by nearest neighbour.
  `FlowSample.run_leiden`. (`igraph` + `leidenalg` were already declared
  dependencies.)
- **Export gated population as FCS.** Right-click any gated population →
  *Export population as FCS…* writes that population's events to a standalone,
  re-importable `.fcs` (FlowJo / FCS Express). Exports the sample's **raw**
  detector values when they're row-aligned with the gated events (so the file
  isn't in transformed coordinates), else the processed data, and carries the
  antibody labels through as `$PnS`. New pure `openflo.pipeline.write_fcs`
  (FlowIO-backed, exported) zeroes non-finite cells and supports
  channel subset/reorder.
- **Marker-expression distributions (violin / ridgeline) by group.** An
  **Expression…** window pools each enabled sample's per-cell values for a
  chosen marker (resolved across fluors by antibody label), groups samples by a
  factor (trial/day, comp-vs-samples, or a name token), and draws a **violin**
  or **ridgeline** plot per group. Significance comes from a per-SAMPLE-median
  comparison (each sample a replicate, not each cell) — also what the GraphPad
  Prism Column export contains. New pure `openflo.stats.group_kde` (KDE per
  group over a shared grid) backs the ridgeline and is exported/tested.
- **Trajectory / pseudotime (GUI + backend).** A **Trajectory…** tool orders
  cells along a differentiation trajectory: a symmetric kNN graph over the
  enabled samples' shared fluor channels (concatenated, so a day-series becomes
  one continuous trajectory), with pseudotime = geodesic distance from a root
  cell chosen at the extreme of a marker (e.g. CD902-high progenitors as t=0).
  It writes a ``pseudotime`` column to every sample (selectable as a plot
  colour) and draws each marker's mean expression along pseudotime — the
  CD902-down / CD901b-up maturation curve — with CSV / Prism XY / figure export.
  Backend (`openflo.trajectory`: `compute_pseudotime`, `robust_root`,
  `pseudotime_trends`) is pure (numpy/scipy/sklearn), subsamples large data for
  the graph and propagates by nearest neighbour, and is exported.
- **Population frequencies & group comparison (GUI + backend) with GraphPad
  Prism export.** A new **Frequencies…** window collects each sample's
  per-population frequency, groups samples by a factor (trial/day, comp-vs-
  samples, or a name token like `Stim`/`Ctrl`), and for a chosen population +
  metric (%Parent / %Total / Count) draws a box+strip comparison with
  significance annotations plus an all-population overview. Statistics pick the
  right test automatically — Mann-Whitney U / Welch t for two groups,
  Kruskal-Wallis / one-way ANOVA + BH-adjusted pairwise post-hoc for more
  (`openflo.stats.compare_groups`). Exports: tidy CSV, **Prism Column** and
  **Prism Grouped** tables (columns = groups, rows = replicates; ragged groups
  padded — paste straight into GraphPad Prism), a stats summary, and the figure
  (White/Transparent/Translucent). Backend (`compare_groups`, `to_prism_column`,
  `to_prism_grouped`, `p_to_stars`) is pure and exported.
- **Spectral unmixing QC + CLI batch-unmix.** New diagnostics for how
  trustworthy an unmix is: a spectral **similarity matrix** (cosine between
  reference spectra — flags fluorophore pairs too collinear to resolve), the
  **condition number** of the spectra matrix, and the **Spillover Spread
  Matrix** (SSM, Nguyen 2013 / Cytek — the spreading error each single-stain
  injects into every other fluor). After an Unmix the GUI opens a **Spectral
  QC** window with similarity + SSM heatmaps, the flagged similar / high-spread
  pairs, and Markdown / PNG export; the condition number and similar-pair
  count are recorded in the audit trail. New CLI mode `--unmix` builds
  reference spectra from `--unmix-controls` (a fluor→FCS JSON map, optional
  `unstained`), unmixes `--unmix-input` FCS into per-fluor CSVs, and writes
  `spectral_qc.{md,json}` + `reference_spectra.png` — so unmixing is no longer
  GUI-only. Backend: `spectral_similarity_matrix`, `spectral_condition_number`,
  `spillover_spread_matrix`, `unmixing_qc` (pure numpy, exported).
- **Provenance / audit trail (GUI + backend).** A new append-only
  `AuditLog` records the meaningful operations of an analysis session in
  order — sample load (with path, event count, compensation source),
  transforms, cleaning, gate add/remove, auto-gate proposals (with their
  quality scores), clustering, batch normalization (with before/after QC
  distance), spectral unmixing, figure export and session reload. A
  **History…** button opens a live viewer that exports the trail to
  **Markdown** (a methods-section-ready table with an OpenFlo-version
  header), **CSV**, or **JSON**. The trail is embedded in the saved session
  and restored on load, so the record of *how* a result was produced travels
  with it. Pure/stdlib backend (`openflo.audit`), fully unit-tested.
- **Trustworthy automated gating (GUI + backend).** The **Auto-gate** button
  (previously disabled — its single-contour heuristic mis-placed gates) now
  opens a dialog offering three well-posed, reviewable methods, each reported
  with a quality score in the status bar:
  - *Singlet gate* — a robust FSC-A/FSC-H ratio band (median ± k·MAD) emitted
    as a polygon; reports the fraction kept and ratio CV (`auto_singlet_gate`).
  - *Find populations (GMM ellipses)* — fits a Gaussian mixture on the current
    X/Y plot, picks the component count by BIC, and emits one **ellipsoid gate**
    per population at a chi-square coverage radius, each tagged with its weight
    and a separation score so overlapping (untrustworthy) splits are flagged
    (`gmm_ellipse_gates`).
  - *1-D threshold* — the existing valley/Otsu split.
  Every proposal is added as an ordinary undoable gate to accept / tweak /
  delete — review, not auto-apply. `describe_gate` now names polygon/rect gates
  and renders ellipsoid gates (previously shown as `? ellipsoid`).
- **Multi-panel figure layout / export (GUI).** A **Figure…** button assembles
  the current plot into a publication-style small-multiples figure: one panel
  per sample (current channels), one panel per channel pair (samples overlaid),
  a samples × pairs grid, or a single panel. Channel pairs accept marker labels
  or channel names (e.g. `CD902/CD901b, CD901b/CD903`). Each panel reuses the live
  rendering pipeline (mode, density/colour, axis scales, gates) via an
  axes-swap (`_render_into`), so panels match the on-screen plot exactly. A
  preview window saves to PNG / PDF / SVG / TIFF at 300 dpi, with a
  **background** option — White (default), Transparent, or Translucent
  (50%) — for placing publication figures on a coloured page / poster.
- **Spectral unmixing workflow (GUI).** An **Unmix** button designates loaded
  single-stain controls (→ fluorophore) + an unstained control, builds the
  reference spectra (with an autofluorescence endmember) and unmixes every
  other loaded sample into per-fluor `U:` abundance channels (OLS, optional
  non-negative) that become plottable/gateable, plus a spectrum-signature
  plot. Wraps the `spectral.py` backend.
- **Batch correction (CytoNorm).** The flow-cytometry standard for removing
  technical batch/acquisition variation: FlowSOM-metacluster the pooled data,
  then per metacluster + channel quantile-normalize each batch onto a shared
  goal distribution. One engine, two modes — `goal` (CytoNorm 2.0, control-
  free, default) and `controls` (classic, fit on per-batch controls; CLI-only).
  The fitted model serializes and applies to new samples; a QC report gives
  per-channel Wasserstein before/after. GUI: a **Batch-norm** button (2.0,
  groups by trial/day). CLI: `--batch-correct` with `--cytonorm-mode` /
  `--cytonorm-control` / `--cytonorm-metaclusters`.
- **Backgating.** Right-click a gate/population → *Backgate (show on plot)*
  projects its events, coloured, on top of the current plot — so you can see
  where a downstream population/cluster sits on any axes. Multi-select gives
  several colours + a legend; *Clear backgating* removes them.
- **Auto-clean drop-count readout.** Each auto-clean gate row in the tree now
  shows how many events the recipe removes — `autocleaned sample — drops N
  (X%)` — with a per-method breakdown under it (each method's standalone
  contribution, shown even when toggled off so you can preview it). Computed on
  the full sample and cached by data identity + recipe signature.
- **Staining-panel `.xlsx` → channel labels (CLI).** `--panel <file>` (or
  `--panel auto`, which searches the trial folders and a few ancestor levels)
  reads a CD↔fluorophore sheet and maps each fluorophore to its detector
  channel, merged with `--labels`. New `read_staining_panel` / `find_panel_xlsx`.
- **Per-group marker-pair scatters (CLI).** Every group now emits, for each
  pair in `--pairs` (default CD902/CD901b, CD901b/CD903, CD902/CD903), an *overlay*
  (all samples on one axes, coloured by sample) and a *grid* (one density panel
  per sample, shared limits). New `save_group_pair_scatters`.
- **Adjustable plot point cap.** A **Max points** control (presets + free
  entry, `250k`/`All` accepted) replaces the fixed 60 k scatter cap; drives
  scatter / pseudocolor / contour, updates the tree's shown/total counts, and
  persists in the session.
- **“Show cleaned-out events” overlay.** A plot-control toggle that draws the
  events the auto-clean recipe removes *in red, on top* of whatever's plotted —
  computed on the full sample and **bypassing the display cap**, so a small
  error rate stays visible against the full population instead of being
  subsampled away. Scatter modes overlay red dots (with a count); histogram
  mode overlays the removed events' channel distribution scaled to be visible.
  Reflects the current recipe and persists in the session.

### Changed
- **Config-driven batch runner.** `scripts/run_analyses.py` reads a JSON
  config (default the git-ignored `private/analysis_config.json`; see
  `scripts/analysis_config.example.json`) describing analyses via reusable
  `group_by` strategies — no data paths baked into tracked code. `--dry-run`
  resolves + verifies groups without clustering. Keeps the tracked tree
  generic so real experiment paths stay in `private/` (git-ignored).
- **Smoother density rendering.** Pseudocolor samples each event's colour by
  **cubic** interpolation of the smoothed density field (C2-continuous, so no
  per-cell colour blocks *or* residual bin-grid box facets), with an adaptive
  smoothing floor, and colours via `PowerNorm` so large samples no longer wash
  out to one flat hue. Histograms render as kernel-smoothed filled curves
  instead of chunky step bars. Contour density is zero-padded so every level
  closes.
- **GUI caps BLAS threads at startup** (mirroring the CLI) so OpenBLAS can't
  exhaust memory and abort the console-less launch under pressure.
- **Auto-clean gate.** A new **Auto-clean** button adds an *“autocleaned
  sample”* recipe gate (a collapsible group of toggleable cleaning methods —
  debris, doublets, margin/saturation, flow-rate bubbles/clogs, signal drift).
  It stores the *calculation*, not coordinates: its mask is the AND of the
  enabled methods, recomputed from each sample's own data, so copying it to
  other samples re-runs the cleaning per sample rather than reusing one
  sample's geometry. Build downstream gates under it to gate on cleaned events.
  Not FlowJo-representable — WSP export drops it and re-roots any children.
- **Folder drag-and-drop import.** Dropping a folder recurses into its
  `.fcs`/`.wsp` files; dropping a parent of several trial folders imports each
  independently. A bounded background load queue (fixed worker pool) replaces
  one-thread-per-file so large folder drops can't exhaust memory, with a
  determinate progress bar showing *N/M loaded*.
- **Histogram Y-axis selector** — Fraction (default) / Count / % of Max. Raw
  Count honours the auto-downsample toggle (and bypasses the scatter-only 60k
  cap) so counts are truthful.
- **Event counts in the Samples & Gates tree.** Each sample row shows its
  event count, displayed as `shown/total` when auto-downsampling scales it to
  the smallest sample (and updating when the toggle changes).
- **Auto-clean parameter dialog.** Double-click an auto-clean gate (or method
  row), or right-click → *Edit auto-clean parameters…*, to tune each method's
  enabled flag and parameters (bin counts, MAD thresholds, doublet tolerance,
  an optional manual debris FSC cutoff).
- **Auto-clean masks are cached** per (sample data, recipe) and reused across
  replots — recomputed only when the data or recipe changes — so gating on
  cleaned events stays responsive on large samples. The mask is computed on the
  full sample data (a per-acquisition property), so filter and highlight views
  flag the same events even when a plotted axis is sparse (e.g. an embedding).

### Changed
- **Imported day groups split into Comps + Samples subgroups.** When a day
  group contains compensation controls (names matching comp / control /
  (un)stained), the tree shows a *Samples* sub-header (expanded) and a *Comps*
  sub-header (collapsed by default); each subgroup's ✓ toggles its members'
  display. Days without comps list samples directly as before.
- **Imported gates load disabled.** Gates brought in with no explicit enabled
  flag (e.g. from a `.wsp`) start unchecked, so a freshly-loaded sample isn't a
  wall of active toggles. A restored session's gates keep their saved state.
- **Drag samples between groups.** A sample row can now be dragged to another
  day, or between the Comps and Samples subgroups, to fix a mis-import or for
  convenience (a manual Comps/Samples choice overrides the name-based guess).
  Multi-selection is honoured, and the regrouping persists in saved sessions.
- **“Clear all” keeps auto-clean gates by default**, with a checkbox in the
  confirm dialog to also clear them — so a bulk gate wipe doesn't discard the
  cleaning foundation.
- **Folder grouping is now by collection “Day N”.** `derive_trial_name` scans
  ancestor folders for a `Day N` token (at whatever depth it sits) and groups
  by it, falling back to the grandparent folder when absent; day groups sort
  numerically. Samples whose filenames repeat across days are disambiguated
  (e.g. `… [Day 9]`) so identical names no longer silently overwrite one
  another.
- **“Clear all” now clears all gates but keeps the samples** (undoable),
  reversing the 1.0.0 behaviour where it removed every sample. **Clear** now
  acts on the selection: a gate (cascade), a sample's gates, or a whole
  trial's gates — never removing samples (use **Remove** for that).

## [1.0.0] — 2026-05-29

First public release.

### Fixed
- **UMAP/TriMap runs no longer flash a console window** on Windows — the
  per-unit worker subprocess (and the Cancel `taskkill`) launch with
  `CREATE_NO_WINDOW`.
- **"Clear all" now actually clears the panel.** It previously only emptied
  the active sample's gates; it now removes every loaded sample and all gates
  (confirmed, since sample removal isn't undoable).
- The **Auto-gate** button is greyed out for now — its density heuristic
  mis-placed gates often enough to be untrustworthy.

### Changed
- **Repo layout consolidated.** Loose root scripts moved into folders —
  `smoke_test.py` → `scripts/`, `HANDOFF.md` → `docs/`; the top level now
  keeps only standard docs, config, and launchers.
- **Statistics is strictly population-based.** The window accepts only gate /
  population rows — dragged from the Samples & Gates panel or from a *gated*
  Pipeline Workspace item — never whole samples or trials. The two Import
  buttons (**Import S&G gates** / **Import workspace**) REPLACE the current
  set; dragging a gate APPENDS. A **Source** column tags each row
  `editor` / `workspace` / `editor+workspace`.
- **Editor bottom-left buttons unified.** Clear / Clear all / Copy / Pops are
  now equal-width and compact (↶/↷ stay as small icon buttons), making room
  for the new log pane.
- Selecting a **trial** row and pressing **Delete** (or **Remove**, or
  right-click → *Remove trial*) now clears that trial's samples and gates
  (confirmed).
- **Pipeline default grouping is now by day, not a fixed two-group split.**
  With no `--groups`/`--samples`, OpenFlo discovers every folder that
  directly holds FCS files — point it at a single PARENT and each
  sub-folder becomes its own day/group, sampled independently and
  compared across days in one analysis. Folder names are tidied to
  `Day N` when a day token is present; duplicate day names are
  disambiguated by parent. Explicit `--groups` and the legacy
  `--samples` split still work; `DEFAULT_GROUPS` remains the final
  fallback.
- **Per-sample FMO assignment.** A group's `samples` entry may be a
  plain string (inherits the group's `fmo_set`) or
  `{'name', 'fmo_set'}` to point one sample at a different FMO control
  set. FMO thresholds + both run modes resolve per sample. Compensation
  and antibody labels were already per-sample-automatic (each FCS's
  `$SPILL` / `$PnS`).
- **The gate editor is now the entire GUI.** `openflo-gui` opens straight
  into the editor (it owns a hidden Tk root); closing it exits. Pipelines
  run from the editor's docked **Pipeline Workspace** — drag samples /
  gated populations in and Run. The separate pipeline-config window was
  removed (see *Removed*).
- **Pipeline Workspace runs Phenograph + UMAP + TriMap per RUN UNIT, each
  in its own subprocess.** A *unit* is a **group's samples co-embedded into
  one UMAP** (events tagged by source sample); a **Concatenate** toggle
  merges all groups into a single UMAP so groups compare in one embedding
  (FlowJo-style); loose items run on their own. Each run writes a
  cluster-frequency CSV, a **cluster × group/sample composition CSV**, and
  embedding PNGs coloured by cluster *and* by source. Embeddings use the
  proper per-marker channels (height/width detector duplicates dropped) on
  an up-front subsample. A native crash / hang / OOM is isolated to that
  child (the GUI survives); **Cancel** terminates the job's whole process
  tree; a crashed/OOM unit is requeued once at a lower event cap, then
  skipped. The editor's Undo button also reverts workspace edits;
  workspaces save/load to JSON; a Results viewer shows the outputs.

### Removed
- **The legacy pipeline run-plan / staging window (the `App` class) and
  its in-process + subprocess run engine.** It was discontinued — most of
  its features were unreliable (crashes / restart loops). ~3,900 lines
  removed; its role is taken by the Pipeline Workspace. Also dropped the
  now-unused Windows Job-object / memory-watchdog / GPU-probe
  infrastructure and `tests/test_run_plan.py`.

### Added
- **Collapsible in-app log pane.** A "Show log" toggle at the bottom of the
  editor's left column reveals a small terminal that mirrors stdout/stderr
  (diagnostics, tracebacks) without needing a console; "Clear log" empties it.
- **Pipeline Workspace item drag.** Drag an item between groups — or onto
  empty space to pop it back to the top level — to fix a mis-drop. Dragging a
  *gated* item onto an open Statistics window adds its population.
- **In-editor clustering + the full cluster→name→use loop.** A "Cluster…"
  button runs Phenograph or FlowSOM (+ optional UMAP) on loaded samples in
  a worker thread, then auto-imports the result as populations and switches
  the plot to the UMAP coloured by the label. Population import is now
  generic — the "Populations…" menu detects any present label column
  (`cluster`, `flowsom_meta`, cell-cycle phases) and offers import + rename
  for each. Clustered/UMAP'd data can also be brought in from outside via
  **"Load CSV…"** (`FlowSample.from_dataframe` ingests a pipeline
  `*_processed.csv`, preserving cluster/UMAP/flowsom columns); derived
  columns are auto-excluded from marker lists.
- **Spectral unmixing.** New `openflo.spectral`: `build_reference_spectra`
  turns single-stain (+ unstained autofluorescence) controls into a
  reference spectra matrix; `unmix` solves per-event fluorophore abundances
  by least squares (OLS, optional non-negativity); `apply_unmixing` adds
  one abundance column per fluor to a sample. For full-spectrum cytometers
  (Cytek Aurora, BD S8) where compensation alone doesn't apply.
- **Differential abundance / expression.** New `openflo.diffexp`:
  `differential_test` (Mann-Whitney U + log2 fold-change + Benjamini-
  Hochberg FDR) over per-sample feature values, with `cluster_abundance`
  and `marker_expression` builders that turn two groups of samples into the
  per-sample feature dicts. The diffcyt/OMIQ-style comparison OpenFlo
  lacked.
- **FlowSOM clustering + metaclustering.** `FlowSample.run_flowsom()` trains
  a self-organizing map over the marker space, assigns each event to a node,
  and agglomerates nodes into metaclusters — writing `flowsom` (node) and
  `flowsom_meta` (metacluster) columns. Compact, dependency-free
  (numpy + sklearn), fast on large files.
- **More transforms + per-channel transform editor.** `transform_values` /
  `inverse_transform_values` add **arcsinh** and **hyperlog** (and a linear
  pass-through) alongside logicle/log, with FlowJo's t/m/w/a knobs (arcsinh
  uses an intuitive `cofactor`). A "Transforms…" editor in the GUI re-maps
  each channel's transform across all loaded samples by inverting the
  current one and applying the new — no re-compensation needed.
- **Boolean gates (AND / OR / NOT).** New `boolean` gate kind combining
  other gates' cumulative masks (cycle-guarded). Build one from the gate
  tree's right-click menu ("Create boolean gate…"); it toggles, highlights,
  filters, and feeds the stats table like any population. Dropped from
  `.wsp` export with a lossy-export note.
- **Automated density-based gating (auto-gate).** `auto_threshold` (valley
  between the two density modes, else Otsu) and `auto_polygon_gate` (a
  contour around the dominant 2-D density mode). An "Auto-gate" button
  proposes a threshold (histogram) or polygon (2-D) for the active sample
  to accept or tweak.
- **Undo / redo in the gate editor.** Ctrl+Z / Ctrl+Y (and ↶/↷ buttons)
  over a snapshot history of the gate state. Every structural change —
  add, delete, drag, reparent, paste, cluster/cell-cycle import,
  annotate — is one undoable step (mutations in a single gesture coalesce);
  bulk session/template loads don't pollute the history.
- **Cell-cycle recognition (DNA content).** `FlowSample.cell_cycle()`
  auto-detects a DNA-stain channel (PI / DAPI / FxCycle / 7-AAD / Hoechst /
  DRAQ5 / …; `find_dna_channel`), optionally pre-gates singlets on the
  DNA-A vs `-W`/`-H` ratio (doublet exclusion), then models the histogram
  (`analyze_dna`): locates the G1 peak and the G2/M peak at ~2× DNA,
  estimates each peak's robust spread, and assigns every event a phase
  (G1 / S / G2M / sub-G1 / >G2M) → %G1/%S/%G2M. Writes a categorical
  `cell_cycle` column. In the editor, a "Cell cycle…" button runs it on
  the active (or all) sample(s), surfaces each phase as a selectable
  population (new `category` gate kind), and shows a DNA histogram +
  phase-percentage window.
- **Acquisition QC now detects clogs, bubbles, and saturation.**
  `AcquisitionQC` gained two detectors beyond the existing signal-drift
  one: **flow-rate anomalies** (time bins whose event count is a MAD
  outlier, plus empty interior bins — clog collapses and bubble gaps/
  bursts) and **margin/saturation events** (per-event removal of pile-ups
  at a channel's ceiling). All three combine into one clean-event index;
  `qc.report` breaks down removals by category. A clean acquisition trips
  none of them.
- **TriMap and PaCMAP dimensionality reduction.** `FlowSample.run_trimap()`
  and `run_pacmap()` mirror `run_umap` (shared `_embedding_input` /
  `_store_embedding` helpers), writing `TRIMAP1/2` and `PACMAP1/2`. Both
  are optional (`pip install openflo[embed]`) and degrade gracefully when
  not installed. They preserve global structure better than UMAP on some
  panels.
- **Voltage titration / Stain Index tool.** New `openflo.voltage` module +
  `openflo-voltage` CLI: point it at a titration series (one FCS per PMT
  voltage) and a channel, and it reads `$PnV` per detector, auto-splits the
  negative/positive populations (2-component GMM), computes per-voltage
  Stain Index = (med⁺−med⁻)/(2·rSD⁻) and the robust CV of the negative,
  and recommends the lowest voltage on the SI plateau. Generalized — any
  channel, any file set; pure metric layer is independently importable as
  `VoltageTitration`.
- **Plot axes resolve by antibody label per sample.** When overlaying
  samples whose marker sits on different fluorophores, picking an axis
  (a detector from the global panel) now resolves to *each* sample's own
  detector by antibody label (`_axis_alias_for_sample`), so the samples
  overlay on a common label axis instead of being dropped. The chosen
  name is aliased onto the sample's own column (the original detector
  column stays, so per-sample gate masks are unaffected); a sample that
  lacks the marker entirely is simply skipped. Completes the label-first
  follow-up to gate-by-label retargeting.
- **Clusters as selectable, annotatable populations in the editor.** A
  "Clusters…" button imports each clustering label (the pipeline's
  `cluster` column) as a root population — a new `cluster` gate kind
  whose mask is `cluster == id` (`gate_to_mask`; a missing column selects
  nothing rather than no-op all-True). Imported populations toggle,
  highlight, filter, and feed the statistics table like any gate. An
  "Annotate clusters…" dialog names them with phenotypes, persisted in
  the session's `cluster_labels` slot and shown as the population name.
  Cluster populations have no FlowJo geometry, so the `.wsp` export
  drops them with a clear lossy-export warning.
- **Gate templates retarget by antibody label.** Saving a template now
  stamps each gate's channel with its antibody label; applying that
  template to a sample where the marker sits on a *different* detector
  retargets the gate to that sample's detector (`relabel_gate_for_sample`).
  So a CD901b gate applies wherever CD901b lives in each sample, across
  panels — compensation is unaffected (only which column the gate
  reads changes).
- **Per-sample FMO override in the config GUI.** A group's samples
  field accepts `name:FMOset` to point one sample at a different FMO
  control set (e.g. `m1, m2:Late, m3`); `_get_groups` emits the
  per-sample dict form the pipeline resolves. A hint documents the
  syntax.
- **Cross-sample label-first tying + common-fluor warning.** The same
  antibody can sit on a different fluorophore across samples/days, so
  cross-sample analysis now aligns by antibody **label**, not detector
  (compensation stays keyed on detectors — each sample compensates its
  own `$SPILL`). New `openflo.pipeline` utilities: `align_fluor_labels`
  (common labels + per-sample label→detector + missing map),
  `common_fluor_warning`, and `concatenate_by_label` (merge samples on
  the common label set, renaming each sample's fluors to labels). The
  statistics table now names per-channel columns by **each sample's own**
  label, so a marker on different fluors merges into one column
  (`Median CD901b`) across samples. The editor flags a non-common fluor
  panel on sample load and in the Statistics window; non-common labels
  are simply blank where absent.
- **Population statistics table (FlowJo-style).** A "Statistics…" window
  in the editor tabulates, per sample × population (gate node, evaluated
  as the cumulative gate chain): Count, %Parent, %Total, and per-channel
  Median / Mean / CV. Columns are modular (checkbox toggles); the table
  exports to analysis-ready CSV. Populations show a FlowJo-style path
  (`Cells/Singlets/CD901b+`). Computed on full sample data, not the plot
  downsample.
- **Full FlowJo gate parity — ellipsoid + quadrant.** `WspReader`
  parses `EllipsoidGate` (mean + covariance + distanceSquare) and
  `QuadrantGate` (two dividers → 4 linked rects); `WspWriter` emits
  both (collapsing a `quad_set` rect group back into one QuadrantGate);
  `gate_to_mask` evaluates ellipsoids via squared Mahalanobis distance.
  Round-trip is self-consistent (our writer ↔ reader); FlowJo v10's
  exact serialization still needs validation against a real file.
- **Editor: ellipsoid rendering + interactive Ellipse tool.** Ellipses
  render (rotated too, via covariance eigendecomposition); a new
  Ellipse tool draws them, and the Edit tool moves / resizes (drag rim)
  / rotates (drag grip) them.
- **`.flowsession` save/load.** Captures the full editor state —
  samples (by path + colour + plot-enabled), per-sample gates at full
  fidelity (incl. ellipsoid / quadrant / colour / enabled), per-channel
  scale + range, plot mode, channel labels, downsample toggles, and a
  reserved `cluster_labels` slot. Autosaves to
  `~/.openflo/last_session.flowsession` on editor close and offers to
  resume it on next open. Save/Load Session buttons in the editor.
- **Batch template application.** "Load Template…" now pops a dialog to
  choose which loaded samples to apply to (multiselect + select all /
  none) and whether to **overwrite** each target's gates or **add to**
  them. Previously a template loaded into the active sample only. Gates
  referencing channels a target sample lacks are reported in a
  post-apply warning (they install but sit inert).
- **Lossy-export warning.** Exporting to `.wsp` now checks for
  OpenFlo-only state the FlowJo schema can't hold (custom per-channel
  axis scales / ranges, disabled gates, cluster labels) and warns
  before writing, offering to save a full `.flowsession` instead.
  Gates + compensation always survive, so a plain gating export
  doesn't nag.
- **End-to-end CLI tests** (`tests/test_cli_e2e.py`). Two tiers:
  fast `--help`-based wiring checks (always run — catch console-
  script breakage + flag-parsing regressions); and a full-pipeline
  subprocess run against the synthetic FCS, opt-in via
  `OPENFLO_RUN_SLOW_TESTS=1` (it runs Phenograph + UMAP, ~35 s warm
  but timing-sensitive under load, so it's gated like the real-data
  fixtures rather than making the default suite flaky).
- **WSP per-sample extract tests** (`tests/test_wsp_writer.py`) —
  exercise the `extract_gates(sample_node=...)` kwarg added
  during the gate-editor WSP-ingest work. Multi-sample synthetic
  workspace, per-sample subsetting, parent_id chain preservation,
  default-walk regression.
- **OSS infrastructure** — `.github/ISSUE_TEMPLATE/` (bug + feature
  + config routing questions to Discussions), `PULL_REQUEST_TEMPLATE`
  with a "Scientific impact" section, `.pre-commit-config.yaml`
  (trailing-whitespace, EOF, large-files, ruff check + format),
  `environment.yml` (conda mirror with optional RAPIDS).
- **`docs/algorithms.md`** — ~250 lines covering compensation
  sources + optimizer heuristics, logicle T/M/W/A defaults with
  FlowJo parity notes, FMO threshold rationale, Phenograph k
  rule-of-thumb table, subsample + KD-tree-assign trick, GPU
  determinism caveats, UMAP defaults, what the pipeline is NOT
  good at. Cites Parks 2006, Levine 2015, McInnes 2018, Roederer
  2011. README links via a new `## Algorithms` section.
- **README "Common workflows" section** — three concrete examples
  (single-sample GUI exploration, multi-trial batch run with
  `--groups` + `--fmo-sets` + `--export-wsp`, `openflo-compare`
  against a FlowJo workspace).
- **Vulture dead-code config** in `pyproject.toml` `[tool.vulture]`
  with documented false-positive exclusions for PEP-562 hooks,
  public API surface, and ctypes Structure fields.

### Changed
- **`pipeline.py` lazy-imports `matplotlib.pyplot`.** Moved from
  module-top to local imports inside the 5 plot methods. Saves
  ~300 ms on `import openflo.pipeline` (1050 ms → 750 ms) —
  matters for the gate editor / compare tool / any WSP-only
  caller. PEP-562 hook now exposes `pipeline.plt` for external
  callers that still want the bare attribute.
- **Gate editor write paths surface failures visibly.**
  `_save_template`, `_export_flowjo_wsp`, and `_apply_save_gates`
  now `messagebox.showerror` on failure in addition to the
  status-bar message. Silent data loss after a Save dialog is
  worse than the alert pop-up.
- **Removed the `_LazyFlowio` proxy** from `gui.py`. Replaced
  with a function-local `import flowio` at the single call site
  in `_inspect_channels_for_labels`. Same lazy effect; 16 fewer
  lines; no `# type: ignore[assignment]` workaround.

## [0.2.0] — 2026-05-27

### Added
- **Gate editor: Edit tool** with modifier-key gestures — left-drag to
  move a vertex/line, shift+drag to translate the whole gate,
  right-click on a polygon vertex to delete (refuses below 3 verts),
  right-click on an edge to insert, alt+left-click anywhere to drop
  a vertex into the polygon under the cursor. Per-tool gesture hint
  shown below the tool selector.
- **Per-channel axis scale + range.** ⚙ buttons next to the X/Y combos
  open a dialog: Linear / Symlog / Log scale, plus optional custom
  (min, max) range. State is keyed by channel name so swapping the
  X combo to a different channel picks up that channel's saved
  preference. Symlog `linthresh` is data-driven (5th percentile of
  |nonzero|, floor 1e-6).
- **Auto-downsample toggles.** "Auto-downsample display to smallest
  sample" (default ON) caps every plotted sample at the smallest
  loaded sample's size for honest overlay comparisons; underlying
  data is untouched. "…and propagate to data" (default OFF) actually
  trims `FlowSample.data` so clustering / stats see the trimmed set.
  Seeded so the same subsample renders across replots.
- **WSP ingest in the gate editor's Add-FCS button.** Picking a `.wsp`
  walks each `<Sample>`, resolves its `<DataSet uri="...">` to a
  local FCS path (tries as-is, then the WSP's own directory, then
  the editor's `fcs_dir`), queues the FCS for load, and stages the
  sample's gate subtree to attach as the FCS finishes parsing.
- `WspReader.extract_gates(*, sample_node=...)` — opt-in per-sample
  walk that reuses the existing parsers. Default behaviour
  unchanged.
- **Log-spaced histogram bins** when a channel's axis scale is `log`
  (linear / symlog continue to use linear-spaced bins). New
  `_hist_bin_edges` helper clamps non-positive lower bounds to a
  small positive floor and falls back to linear when the clamped
  range degenerates.
- Comprehensive unit tests for the new gate-editor helpers
  (`tests/test_gate_editor_helpers.py`, 47 tests) — covers
  `_gid_from_hit`, polygon vertex add/delete/find, downsample floor,
  axis scale apply path, and log-spaced bin edges.

### Changed
- Compensation matrix actually round-trips through the workspace
  export. Both `gui._export_flowjo_wsp` and
  `cli._export_pipeline_workspace` now call `WspWriter.set_compensation`;
  `FlowSample._apply_comp` persists the matrix on
  `self.comp_matrix` / `self.comp_channels` so callers can read it
  back. Two new regression tests in `tests/test_wsp_writer.py`.
- `OptimizeCompensationDialog._autofill_from_dir` — the auto-detect
  for single-stain control files now uses an ordered candidate
  tokenizer (joined form first, then each dash-separated part
  longest-first) instead of the naïve "first dash-separated token"
  heuristic. `FL3-A` now produces tokens `['fl3', 'cy7']`
  instead of just `['pe']`. Ambiguous and unmatched channels surface
  in the status bar.

### Fixed
- **Sample-name collision across groups.** Per-sample tasks were keyed
  by bare sample name in the dispatcher, so two groups (e.g. two day
  folders) containing identically-named FCS (`sample_1.fcs`)
  silently bucketed both results into one group and dropped the other.
  Tasks are now keyed by group+name. Surfaced + guarded by the by-day
  e2e test.
- **Histogram blank rendering on wide-range fluor data.** Non-finite
  values (NaN / ±inf) silently made matplotlib's hist skip entries;
  auto-ranging across samples with vastly different scales (one
  logicle ~0–1, one raw 0–262144) collapsed the narrow-range sample
  into a single bin at zero. Now filters non-finite up-front and
  pins all samples to a shared bin grid built from the union of
  robust per-sample percentile ranges.

## [0.1.0] — 2026-05-27
Baseline version captured for the first OSS-ready release. See git log for
the full pre-OSS feature set (compensation editor, WSP round-trip, GUI
gate editor, comparison tool, GPU clustering, seeded reproducibility).
