#pragma once
#include <gkyl_gyrokinetic.h>
void check_layout(gkyl_gyrokinetic_app *app);
void arm_trace(gkyl_gyrokinetic_app *app, long step);
void commit_trace(gkyl_gyrokinetic_app *app, long step, struct gkyl_update_status status);
void finish_trace(gkyl_gyrokinetic_app *app);
