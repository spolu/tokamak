/* Included by twins.deck in the pinned TCV input, replacing only the output loop.
 * One continuous adaptive evolution. No restart or new dt guess between targets. */
  if (!app_args.is_restart || !app_args.use_gpu || app_args.use_mpi ||
      frame_curr != app_args.restart_frame ||
      !(frame_curr == 900 || frame_curr == 505)) return 31;
  FILE *targets = fopen("targets.txt", "r");
  double times[17];
  if (!targets) return 32;
  for (int i=0; i<=16; ++i) {
    if (fscanf(targets, "%lf", &times[i]) != 1) return 33;
    if (i && !(times[i]-times[i-1] > 1.8e-6 && times[i]-times[i-1] < 2.2e-6)) return 34;
  }
  fclose(targets);
  if (times[0] != t_curr) return 35;
  double dt = times[1]-times[0];
  long n = 0;
  for (int lead=0; lead<=16; ++lead) {
    const double end = times[lead];
    while (t_curr < end) {
      if (++n > 80000 || !(dt > 0)) return 36;
      const double proposed = fmin(dt, end-t_curr);
      struct gkyl_update_status u = gkyl_gyrokinetic_update(app, proposed);
      if (!u.success || !(u.dt_actual > 0 && u.dt_actual <= proposed)) return 37;
      t_curr += u.dt_actual;
      printf("TWIN step %ld %.17g %.17g %.17g %.17g\n", n, t_curr, dt, proposed, u.dt_actual);
      dt = u.dt_suggested;
      if (n%25 == 0) fflush(stdout);
    }
    if (t_curr != end) return 38;
    int id = frame_curr+lead;
    gkyl_gyrokinetic_app_write_field(app, t_curr, id);
    for (int s=0; s<2; ++s) gkyl_gyrokinetic_app_write_species_mom(app, s, t_curr, id);
    struct gkyl_gyrokinetic_stat st = gkyl_gyrokinetic_app_stat(app);
    printf("\nTWIN frame %d %.17g %ld %ld %ld %ld\n", id, t_curr, st.nup,
      st.nfeuler, st.nstage_2_fail, st.nstage_3_fail);
    fflush(stdout);
    /* Confirm a checked durable readback before the next interval. */
    int ack;
    if (scanf("%d", &ack) != 1 || ack != id) return 39;
  }
