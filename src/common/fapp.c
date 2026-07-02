/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science */

#include <fj_tool/fapp.h>

#ifdef __cplusplus
extern "C" {
#endif
extern void fapp_sta(char*, int, int);
extern void fapp_end(char*, int, int);
#ifdef __cplusplus
}
#endif

void fapp_sta(char* name, int number, int level) {
    fapp_start(name, number, level);
}

void fapp_end(char* name, int number, int level) {
    fapp_stop(name, number, level);
}
