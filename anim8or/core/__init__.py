"""Core of C64-ANIM8OR: everything that works without a user interface.

    video      import GIF / MP4 frames, centre-crop to 4:3, reduce to 40 x 25 cells
    imageproc  colour adjustments, black/white threshold (manual or automatic)
    packer     the C64-ANIM8OR nibble packer (data format version 3)
    decoder    reference decoder for the packed data (used for self-checks and tests)
    prg        builds the C64 program file from the prebuilt player and the data
    export     writes the data .asm, the player .asm and the .prg
    project    ties everything together: settings -> frames -> packed data
"""
