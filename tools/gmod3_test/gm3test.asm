; GMod3 test cartridge for C64-ANIM8OR
; Bank 0 starts the C64 (CBM80), copies the tester to $C000 and runs it there.
; Every 8 KB bank holds at $8010: "GM3", bank low, bank high, and from $9F00 a
; page whose bytes depend on the bank number. The tester switches every bank in
; ($DE00+high bits, value = low bits) and checks both.
!cpu 6502
!to "gm3test.bin", plain

BANKS_HI = @BANKSHI@            ; number of banks / 256 (1 = 2 MB, 2 = 4 MB, 8 = 16 MB)
MB       = @MB@

SCREEN = $0400
COLRAM = $d800
ptr    = $fb                    ; (2 bytes) screen pointer
bank   = $f7                    ; low bits
bankhi = $f8                    ; high bits
errs   = $f9                    ; number of bad banks (stops at 255)
tmp    = $fa

        * = $8000
        !word cold
        !word cold
        !byte $c3, $c2, $cd, $38, $30           ; "CBM80"
        * = $8010
        !text "GM3"                             ; (bank 0 tag, set by the builder)
        !byte 0, 0

cold:   sei
        cld
        ldx #$ff
        txs
        stx $d016
        jsr $fda3                               ; I/O
        jsr $fd50                               ; RAM test / memory pointers
        jsr $fd15                               ; vectors
        jsr $ff5b                               ; screen
        sei
        ; copy the tester (in bank 0) to $c000
        ldx #0
-       lda code_src,x
        sta $c000,x
        lda code_src+$100,x
        sta $c100,x
        lda code_src+$200,x
        sta $c200,x
        inx
        bne -
        jmp $c000

code_src:
!pseudopc $c000 {
start:  lda #0
        sta $d020
        sta $d021
        ldx #0                                  ; clear the screen, white text
-       lda #$20
        sta SCREEN,x
        sta SCREEN+$100,x
        sta SCREEN+$200,x
        sta SCREEN+$2e8,x
        lda #1
        sta COLRAM,x
        sta COLRAM+$100,x
        sta COLRAM+$200,x
        sta COLRAM+$2e8,x
        inx
        bne -
        lda #<(SCREEN + 1*40 + 1)
        ldy #>(SCREEN + 1*40 + 1)
        ldx #t_title - texts
        jsr print
        lda #<(SCREEN + 3*40 + 1)
        ldy #>(SCREEN + 3*40 + 1)
        ldx #t_size - texts
        jsr print
        lda #<(SCREEN + 5*40 + 1)
        ldy #>(SCREEN + 5*40 + 1)
        ldx #t_bank - texts
        jsr print

        lda #0
        sta bank
        sta bankhi
        sta errs
nextb:  ; show the bank number
        lda bankhi
        jsr hexout_at_bank
        ; switch the bank in
        ldx bankhi
        lda bank
        sta $de00,x
        ; the tag at $8010
        lda $8010
        cmp #$07                                ; "G" (screen code)
        bne bad
        lda $8011
        cmp #$0d                                ; "M"
        bne bad
        lda $8012
        cmp #$33                                ; "3"
        bne bad
        lda $8013
        cmp bank
        bne bad
        lda $8014
        cmp bankhi
        bne bad
        ; the page at $9f00: byte i = i + bank*7 + bankhi*29 + 1 (mod 256)
        lda bank
        asl
        asl
        asl
        sec
        sbc bank                                ; bank*7
        sta tmp
        lda bankhi
        asl
        asl
        asl
        asl
        asl                                     ; *32
        sec
        sbc bankhi
        sbc bankhi
        sbc bankhi                              ; *29
        clc
        adc tmp
        clc
        adc #1
        sta tmp
        ldy #0
-       tya
        clc
        adc tmp
        cmp $9f00,y
        bne bad
        iny
        bne -
        jmp good
bad:    inc $d020                               ; (flash the border)
        lda errs
        cmp #$ff
        beq good
        inc errs
        cmp #0
        bne good                                ; show only the first bad bank
        lda #<(SCREEN + 9*40 + 1)
        ldy #>(SCREEN + 9*40 + 1)
        ldx #t_first - texts
        jsr print
        lda #<(SCREEN + 9*40 + 18)
        sta ptr
        lda #>(SCREEN + 9*40 + 18)
        sta ptr+1
        lda bankhi
        jsr hex2
        lda bank
        jsr hex2
good:   inc bank
        beq +
        jmp nextb
+       inc bankhi
        lda bankhi
        cmp #BANKS_HI
        beq +
        jmp nextb
+
        ; back to bank 0
        lda #0
        sta $de00
        ; result
        lda errs
        bne fail
        lda #5                                  ; green
        sta $d020
        lda #<(SCREEN + 7*40 + 1)
        ldy #>(SCREEN + 7*40 + 1)
        ldx #t_ok - texts
        jsr print
        jmp *
fail:   lda #2                                  ; red
        sta $d020
        lda #<(SCREEN + 7*40 + 1)
        ldy #>(SCREEN + 7*40 + 1)
        ldx #t_fail - texts
        jsr print
        lda #<(SCREEN + 7*40 + 8)
        sta ptr
        lda #>(SCREEN + 7*40 + 8)
        sta ptr+1
        lda errs
        jsr hex2
        jmp *

hexout_at_bank:                                 ; "BANK $hhll OF ..." -> the number
        pha
        lda #<(SCREEN + 5*40 + 7)
        sta ptr
        lda #>(SCREEN + 5*40 + 7)
        sta ptr+1
        pla
        jsr hex2
        lda bank
        ; fall through
hex2:   pha                                     ; A as 2 hex digits at (ptr), ptr += 2
        lsr
        lsr
        lsr
        lsr
        jsr hex1
        pla
        and #$0f
hex1:   tax
        lda hexdig,x
        ldy #0
        sta (ptr),y
        inc ptr
        bne +
        inc ptr+1
+       rts

print:  sta ptr                                 ; text at texts+X (0-terminated) to (A/Y)
        sty ptr+1
        ldy #0
-       lda texts,x
        beq +
        sta (ptr),y
        inx
        iny
        bne -
+       rts

hexdig: !scr "0123456789abcdef"
texts:
t_title: !scr "c64-anim8or  gmod3 cartridge test", 0
t_size:  !scr "size: ", @MBTXT@, " mb  (", @BANKTXT@, " banks of 8 kb)", 0
t_bank:  !scr "bank $0000", 0
t_ok:    !scr "ok - all banks read correctly", 0
t_fail:  !scr "error: $   bad banks", 0
t_first: !scr "first bad bank: $", 0
}
code_end:
!if code_end - code_src > $300 { !error "tester too long" }
!if * > $9f00 { !error "bank 0 too full" }
