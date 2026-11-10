; =============================================================================
;   C64-ANIM8OR fast loader - the C64 part (disk version)
; =============================================================================
; fl_upload  (KERNAL still on) writes the drive part into the 1541 (M-W) and
;            starts it (M-E)
; fl_init    after SEI: the serial bus lines in a known state
; fl_ready   N flag set = the drive has a sector ready (DATA released)
; fl_get     the next byte into A (8 bits, each asked for by a change of CLK);
;            X changes, Y stays
; fl_end     after the last byte of a sector (and after the length 0)
; fl_stop    pull ATN: the drive resets itself
;
; $dd00: bits 0-1 VIC bank (kept), bit 4 CLK out, bit 7 DATA in.

FL_WAIT1 = 18                           ; delay loops (5 cycles each): the drive needs
FL_WAIT  = 9                            ; up to ~75 cycles before the first bit of a
                                        ; byte and ~35 before the others

!zone fl_c64
fl_upload:
        lda #<fl_drive
        sta fl_src
        lda #>fl_drive
        sta fl_src+1
        lda #<$0500
        sta fl_dst
        lda #>$0500
        sta fl_dst+1
.chunk: jsr fl_listen
        lda #"M"
        jsr $ffa8
        lda #"-"
        jsr $ffa8
        lda #"W"
        jsr $ffa8
        lda fl_dst
        jsr $ffa8
        lda fl_dst+1
        jsr $ffa8
        lda #32
        jsr $ffa8
        ldy #0
-
fl_src = * + 1
        lda $ffff,y
        jsr $ffa8
        iny
        cpy #32
        bne -
        jsr $ffae                       ; UNLISTEN: the drive stores the bytes
        lda fl_src
        clc
        adc #32
        sta fl_src
        bcc +
        inc fl_src+1
+       lda fl_dst
        clc
        adc #32
        sta fl_dst
        bcc +
        inc fl_dst+1
+       lda fl_dst
        cmp #<($0500 + fl_drive_end - fl_drive)
        lda fl_dst+1
        sbc #>($0500 + fl_drive_end - fl_drive)
        bcc .chunk
        jsr fl_listen                   ; M-E $0500: the drive part starts
        lda #"M"
        jsr $ffa8
        lda #"-"
        jsr $ffa8
        lda #"E"
        jsr $ffa8
        lda #<$0500
        jsr $ffa8
        lda #>$0500
        jsr $ffa8
        jmp $ffae

fl_listen:
        lda #8
        jsr $ffb1                       ; LISTEN 8
        lda #$6f
        jmp $ff93                       ; SECOND 15 (command channel)

fl_init:
        lda $dd00
        and #$07                        ; VIC bank + RS-232 bit; ATN, CLK, DATA released
        sta fl_dd00
        sta $dd00
        ldy #0                          ; wait until the drive part runs (it
        ldx #0                          ; pulls DATA: busy) - at most ~0.3 s
-       bit $dd00
        bpl +
        dex
        bne -
        dey
        bne -
+       rts

fl_ready:
        bit $dd00                       ; N = DATA released = ready
        rts

fl_get: lda fl_dd00                     ; bit 7: the drive may still be busy with
        eor #$10                        ; the last byte - wait longer
        sta fl_dd00
        sta $dd00
        ldx #FL_WAIT1
-       dex
        bne -
        lda $dd00
        asl
        rol fl_val
!for i, 1, 7 {                          ; bits 6..0
        lda fl_dd00
        eor #$10
        sta fl_dd00
        sta $dd00
        ldx #FL_WAIT
-       dex
        bne -
        lda $dd00
        asl
        rol fl_val
}
        lda fl_val
        rts

; After a sector (and after the length 0): CLK changes twice - the drive
; may go busy after the first change, the second one releases CLK again.
fl_end: lda fl_dd00
        eor #$10
        sta fl_dd00
        sta $dd00
        ldx #FL_WAIT1
-       dex
        bne -
        lda fl_dd00
        eor #$10
        sta fl_dd00
        sta $dd00
        rts

fl_stop:
        lda fl_dd00
        ora #$08                        ; ATN low: the drive resets
        and #$ef
        sta $dd00
        ldx #0
-       dex
        bne -
        and #$f7
        sta $dd00
        rts

fl_dd00: !byte 0
fl_val:  !byte 0
fl_n:    !byte 0
fl_dst:  !word 0

fl_drive:                               ; the drive part (runs at $0500 in the 1541)
!pseudopc $0500 {
        !source "fastload_drive.asm"
}
fl_drive_end:
