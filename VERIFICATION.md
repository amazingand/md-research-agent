# Reproducing the public release checks

Install the tagged source using the README. With the virtual environment active, run:

~~~bash
python -m pip check
python -m unittest discover -s tests
md-research-agent --workspace . inspect examples/peptide_demo/input/1L2Y.model1.pdb
(cd examples/1L2Y-results && sha256sum -c SHA256SUMS)
~~~

The Trp-cage model contains 20 residues and 304 atoms. Select model 1, chain A, residues 2–8 in the web interface to generate a draft protocol. With the optional PyMOL component enabled, the exported figure should select 141 of the 304 atoms. The PML embeds the model and selection for replay. The three production traces in the example each contribute 201 frames. Inspect the uncertainty and scope in the example before interpreting these observations.

The release page supplies the checksum for the wheel. The source tag includes the regression tests and their synthetic fixtures. Optional scientific libraries and a configured renderer enable additional tests.
