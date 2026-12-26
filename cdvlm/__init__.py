"""cdvlm: codec guided frame and token selection for video language models.

Compressed domain statistics are read from an HEVC bitstream with a patched HM
decoder (see ``hm_patch``); frames and patches are selected from them.
"""

__version__ = "0.1.0"
