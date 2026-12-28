  // Replacement observation loop for the single-rank 00225:505 restart.
  if (!app_args.is_restart || !app_args.use_gpu || app_args.use_mpi || frame_curr != 505 ||
      app->num_species != 2 || app->poly_order != 1 || app->local.volume != 13824) return 31;
  int mode, limit;
  double start, end;
  FILE *targets = fopen("pilot.txt", "r");
  if (!targets || fscanf(targets, "%d%d%lf%lf", &mode, &limit, &start, &end) != 4) return 32;
  fclose(targets);
  if (mode < 0 || mode > 1 || !(limit == 0 || limit == 12 || limit == 40) ||
      t_curr != start || !(end-start > 1.8e-6 && end-start < 2.2e-6)) return 33;
  if (!replay_flux(app, 0) || !replay_flux(app, 1)) return 34;
  gkyl_gyrokinetic_app_write_field(app, t_curr, 505);
  for (int i = 0; i < 2; ++i) gkyl_gyrokinetic_app_write_species_mom(app, i, t_curr, 505);
  printf("PILOT ready %d %d %.17g\n", mode, limit, t_curr);
  fflush(stdout);
  int ack;
  if (scanf("%d", &ack) != 1 || ack != 505) return 35;

  // Full intervals include all updates. Screens exclude eight warmup updates.
  int warm = limit ? 8 : 0, count = 0;
  double dt = end-start;
  struct sample first = snapshot(app, mode);
  if (!warm) nvtxRangePushA("pilot");
  while (t_curr < end && (!limit || count < limit)) {
    if (count == warm && warm) {
      first = snapshot(app, mode);
      nvtxRangePushA("pilot");
    }
    if (++count > 3000 || !(dt > 0)) return 36;
    double proposed = fmin(dt, end-t_curr);
    nvtxRangePushA("update");
    struct gkyl_update_status u = gkyl_gyrokinetic_update(app, proposed);
    nvtxRangePop();
    if (!u.success || !(u.dt_actual > 0 && u.dt_actual <= proposed)) return 37;
    t_curr += u.dt_actual;
    printf("PILOT step %d %.17g %.17g %.17g %.17g\n", count, t_curr, dt, proposed, u.dt_actual);
    dt = u.dt_suggested;
  }
  nvtxRangePop();
  struct sample last = snapshot(app, mode);
  if (count <= warm || (limit ? count != limit : t_curr != end) || cudaDeviceSynchronize() != cudaSuccess)
    return 38;
  report(&first, &last);
  // Avoid assigning a real archived frame number to a short timing screen.
  int output = limit ? 900000+limit : 506;
  gkyl_gyrokinetic_app_write_field(app, t_curr, output);
  for (int i = 0; i < 2; ++i) gkyl_gyrokinetic_app_write_species_mom(app, i, t_curr, output);
  printf("PILOT done %d %.17g\n", output, t_curr);
  fflush(stdout);
