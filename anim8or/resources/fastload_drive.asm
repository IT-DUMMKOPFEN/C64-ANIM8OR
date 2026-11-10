; =============================================================================
;   C64-ANIM8OR fast loader - the part that runs in the 1541 drive
; =============================================================================
; Uploaded into drive RAM at $0500 (M-W) and started with M-E. It reads the
; sectors of the data file one after the other (job queue, buffer 0 at $0300)
; and sends them to the C64:
;
;   busy:  the drive pulls DATA low while it reads a sector
;   ready: it releases DATA when the sector is there
;   then:  the length (1..254; 0 = end of the file) and the bytes; every bit
;          is clocked by the C64: each change of CLK asks for the next bit,
;          which the drive puts on DATA (released = 1), bit 7 first
;
; After the end of the file it starts again with the first sector (for
; "play again"). If the C64 pulls ATN, the drive resets itself.
; The first track and sector of the file are patched in by the player.

dl_VIA      = $1800                        ; bit 1 DATA out, bit 2 CLK in, bit 7 ATN in
dl_JOB0     = $00                          ; job code of buffer 0
dl_TS0      = $06                          ; its track and sector
dl_BUF0     = $0300

; (Included by the player inside !pseudopc $0500; all names start with dl_.)
!zone fl_drive
dl_start:
        sei
        lda #$02                        ; busy (DATA low), CLK released
        sta dl_VIA
dl_restart:
        lda dl_first_t
        sta dl_dtrk
        lda dl_first_s
        sta dl_dsec
dl_read:   lda dl_dtrk
        sta dl_TS0
        lda dl_dsec
        sta dl_TS0+1
        lda #5
        sta dl_tries
.job:   lda #$80                        ; dl_read the sector
        sta dl_JOB0
        cli
-       lda dl_JOB0
        bmi -
        sei
        cmp #$01
        beq .ok
        dec dl_tries
        bne .job
        jmp dl_eof                         ; unreadable: the film ends here
.ok:    lda dl_BUF0                        ; the next sector
        sta dl_dtrk
        lda dl_BUF0+1
        sta dl_dsec
        ldx #254
        lda dl_dtrk
        bne +
        ldx dl_dsec                         ; the last sector: up to byte dl_dsec
        dex
+       stx dl_count
        jsr dl_sync
        lda #$00                        ; ready: DATA released
        sta dl_VIA
        txa
        jsr dl_sendbyte                    ; the length
        lda #0
        sta dl_pos
-       ldy dl_pos
        lda dl_BUF0+2,y
        jsr dl_sendbyte
        inc dl_pos
        lda dl_pos
        cmp dl_count
        bne -
        jsr dl_ack                      ; the C64 has the last bit
        lda #$02                        ; busy
        sta dl_VIA
        lda dl_dtrk
        bne dl_read
dl_eof:    jsr dl_sync
        lda #$00                        ; ready
        sta dl_VIA
        lda #0                          ; length 0: the end of the file
        jsr dl_sendbyte
        jsr dl_ack
        lda #$02
        sta dl_VIA
        jmp dl_restart

dl_sendbyte:
        sta dl_sbyte
        ldx #8
.bit:   lda dl_VIA                      ; wait until the C64 changes CLK
        bmi dl_abort                    ; (ATN: stop)
        and #$04
        cmp dl_lastclk
        beq .bit
        sta dl_lastclk
        lda #$00
        asl dl_sbyte
        bcs +                           ; 1: DATA released
        lda #$02                        ; 0: DATA low
+       sta dl_VIA
        dex
        bne .bit
        rts

; After a sector the C64 changes CLK once more: it has read the last bit, the
; drive may pull DATA (busy) now. (It changes CLK back before the next sector.)
dl_ack:
-       lda dl_VIA
        bmi dl_abort
        and #$04
        cmp dl_lastclk
        beq -
        sta dl_lastclk
        rts

; Before a sector: the C64 has CLK released again - wait for that, it is the
; state the next change starts from.
dl_sync:
-       lda dl_VIA
        bmi dl_abort
        and #$04
        bne -
        sta dl_lastclk
        rts

dl_abort:  lda #$00
        sta dl_VIA
        jmp ($fffc)                     ; reset the drive

dl_first_t: !byte FL_FIRST_T                ; (set by the player)
dl_first_s: !byte FL_FIRST_S
dl_dtrk:     !byte 0
dl_dsec:    !byte 0
dl_tries:   !byte 0
dl_count:   !byte 0
dl_pos:     !byte 0
dl_sbyte:   !byte 0
dl_lastclk: !byte 0
dl_end:
