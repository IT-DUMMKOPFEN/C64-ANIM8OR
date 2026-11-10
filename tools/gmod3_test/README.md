# GMod3 test cartridge

Checks whether a device can run GMod3 cartridges (CRT type 62) of 2, 4 and
16 MB: bank 0 starts the C64 (CBM80), copies the tester to $C000, and the
tester switches in every 8 KB bank ($DE00 + high bits = low bits) and checks a
tag at $8010 and a bank-dependent page at $9F00.

    cd tools/gmod3_test && python3 build.py     # needs ACME

Result: green border "OK - ALL BANKS READ CORRECTLY", or red border with the
number of bad banks and the first one. Verified in VICE (x64sc, 2/4/16 MB).
