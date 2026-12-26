# robot-data-diff revision study — 2026-12-25

## Headline

**7 of 114 checked datasets (6.1%) had existing episode values changed between their earliest and latest data-bearing revisions.** 95% Wilson interval: 3.0%–12.1%.

Against Claude's pre-set thresholds (≥5% = problem is real; <2% = rare): the point estimate is **above the 5% line**, but the interval crosses it, so this sample says "real, probably at or above 5%" rather than proving ≥5% firmly. It clearly rules out the <2% "rare" verdict at the point-estimate level, though the interval's low end (3.0%) is above 2% too.

Important nuance: only 2 of the 7 were the pure silent case (same episode inventory, some episodes changed, none added/removed). The other 5 changed existing episodes alongside additions or removals — in several, every overlapping episode changed, which looks like a re-upload/replacement of the dataset under the same repo rather than a quiet edit. Both are cases where a user who pinned nothing would train on different data than before; only the first kind is invisible from episode counts alone.

## Method

- Sampling frame: all 45,620 public Hugging Face datasets tagged `library:lerobot` (listed via the public API, 2026-12-25), gated excluded, shuffled with seed 20261225. No cherry-picking; known cases (e.g. pickplace) were not seeded in and did not fall in the checked set.
- For each candidate: list commits (public API, no login). A revision counted as data-bearing if `meta/info.json` exists at that commit (checked among the 8 newest and 8 oldest commits). Compared the **earliest** data-bearing revision vs the **latest** — a cumulative lifetime test, which biases the rate up versus a single consecutive-revision step.
- Diff: robot-data-diff 0.3.0 (PyPI), `--no-quality --format json`, on the two revisions' `meta/` files only (info.json + episode metadata; no videos, no frame data). Metadata stats fingerprint plus schema (including joint names, new in 0.3.0).
- Verdict "changed existing values": at least one episode present in both revisions (matched by content/index auto-matching) with changed stats. Episodes only added, format conversion with identical stats, and codebase_version changes do **not** count. Schema drift counted separately.
- Stopped short of the 200 target: anonymous HF rate limits returned HTTP 429 repeatedly; each run stopped on 429, cooled down, and resumed slower. Wrapped up at 114 checked on request rather than pushing to 200.

## Sample

- Candidates processed: 133; checked: 114; skipped: 19 (only_one_data_revision: 7, diff_failed: 4, http_429: 3, large_meta_skipped: 3, no_info_json_recent: 2).
- Formats: v3.0→v3.0: 100, v2.1→v2.1: 13, v2.1→v3.0: 1.
- Median episodes: 20 (old) → 20 (new). Median downloads (30d): 98. Created range: 2025-04-20 to 2026-12-24.
- No change at all (same episodes, same stats): 95 of 114. Episodes added in 13, removed in 4, moved/renumbered in 2. Schema drift (incl. joint names): 0.

## The changed cases

| Dataset | Episodes old→new | Added | Removed | Changed | Unchanged | Commits |
|---|---:|---:|---:|---:|---:|---:|
| ethanCSL/openarm_pringles_lerobot_real_to_sim_10_3cam_v03_loose | 159→138 | 0 | 21 | 138 | 0 | 3 |
| haoo27/eval_blue_200_1 | 50→7 | 0 | 43 | 7 | 0 | 5 |
| Aneeshers/real01b-mug-tree-r0-eval2mono-plus10-blind | 5→40 | 35 | 0 | 5 | 0 | 14 |
| taeyoungss/eval_SmolVla_grabV1 | 3→3 | 0 | 0 | 3 | 0 | 5 |
| peerlesssa/so100_test-1 | 2→12 | 10 | 0 | 2 | 0 | 9 |
| wlsgn1217/record-test0 | 2→2 | 0 | 0 | 2 | 0 | 5 |
| mingshine/so101_level1 | 1→20 | 19 | 0 | 1 | 0 | 7 |

## Limitations

- Earliest-vs-latest is cumulative over each dataset's whole life, not per-revision; a consecutive-revision study would likely find a lower rate.
- Metadata-only (`--no-quality`): frame-level changes that leave per-episode stats identical (e.g. shuffled frames) are invisible here, so this is a floor for true value changes, not a ceiling.
- Completion bias: within the shuffled candidate list, datasets that finished checking first (smaller/faster metadata) are over-represented because runs stopped on rate limits; 3 candidates were skipped for very large metadata (>30 files or >10 MB).
- The frame is `library:lerobot`-tagged datasets only (45,620), not every LeRobot-format dataset on the Hub.
- "Changed" is stats-fingerprint change; it does not by itself prove the change was silent/unannounced by the dataset author, nor that it hurt a training run.
- Sample size 114, not 200: the 95% interval (3.0%–12.1%) crosses the 5% threshold.

## All checked datasets

| Dataset | Format | Episodes old→new | Added | Removed | Changed | Moved | Unchanged | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1ys1/rollout_pi0-doubletask-v2_20261002_144007 | v3.0→v3.0 | 2→2 | 0 | 0 | 0 | 0 | 2 | ok |
| 3cda2225/record-testN | v3.0→v3.0 | 30→30 | 0 | 0 | 0 | 0 | 30 | ok |
| aarontung/g1-plate-into-rack | v3.0→v3.0 | 116→100 | 0 | 16 | 0 | 93 | 7 | ok |
| adungus/robo-eval-bpp-v1 | v2.1→v2.1 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| ahja777/pick_and_place_20261110_104402 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| ajaysri/box_open_collections_lerobot_v3 | v3.0→v3.0 | 63→63 | 0 | 0 | 0 | 0 | 63 | ok |
| andreaskoepf/dk1_cable_tie_2026-06-11 | v3.0→v3.0 | 98→98 | 0 | 0 | 0 | 0 | 98 | ok |
| Aneeshers/real01b-mug-tree-r0-eval2mono-plus10-blind | v3.0→v3.0 | 5→40 | 35 | 0 | 5 | 0 | 0 | CHANGED |
| AppliantRobotics/rollout_eval_merged_block_rtc_20260811_191714 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| arasi233/board_layout_sim_replay_experimental | v3.0→v3.0 | 21→21 | 0 | 0 | 0 | 0 | 21 | ok |
| asdffaawe/record_20260715_111223 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| asdl-unist/rollout_last_20260826_163340 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| ases200q2/UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_diffucult_1 | v3.0→v3.0 | 4→4 | 0 | 0 | 0 | 0 | 4 | ok |
| Autobrik/deploybench-camshaft-tending | v3.0→v3.0 | 100→100 | 0 | 0 | 0 | 0 | 100 | ok |
| AutoRLBench/armnet_c27-dsrl-c01-day_train_300 | v3.0→v3.0 | 100→100 | 0 | 0 | 0 | 0 | 100 | ok |
| AutoRLBench/armnet_c27b-rlt-c03-day_train_459 | v3.0→v3.0 | 41→41 | 0 | 0 | 0 | 0 | 41 | ok |
| bibi0108/open_top_drawer_place_block_20261026_202727 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| BravoRobots/nvidia3 | v3.0→v3.0 | 50→50 | 0 | 0 | 0 | 0 | 50 | ok |
| brossano/box_pickup_gen_20260908_011945 | v3.0→v3.0 | 8→50 | 42 | 0 | 0 | 0 | 8 | ok |
| Chibaa/0809_20260809_124115 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| cupnb/eval_Cube_2Color_3 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| cwhite098/benchy4 | v2.1→v2.1 | 2→22 | 20 | 0 | 0 | 0 | 2 | ok |
| dexsuite/drill_to_point_franka_allegro | v3.0→v3.0 | 50→50 | 0 | 0 | 0 | 0 | 50 | ok |
| dexsuite/lift_franka_franka_umi_tacticle | v3.0→v3.0 | 50→50 | 0 | 0 | 0 | 0 | 50 | ok |
| di-techinnova/so-arm-101-general | v3.0→v3.0 | 83→290 | 207 | 0 | 0 | 0 | 83 | ok |
| di-techinnova/so-arm-101-pouring-0.1 | v3.0→v3.0 | 135→135 | 0 | 0 | 0 | 0 | 135 | ok |
| digas99/so101_tray_train_v2corr | v3.0→v3.0 | 298→298 | 0 | 0 | 0 | 0 | 298 | ok |
| Do-Hyun-robot/train_v1_BGR_20260718_170250 | v3.0→v3.0 | 20→20 | 0 | 0 | 0 | 0 | 20 | ok |
| DQwalk/so101_place_2cam_cell3_20261026_163222 | v3.0→v3.0 | 30→30 | 0 | 0 | 0 | 0 | 30 | ok |
| DreamMachines/actuator_unboxing_1h_HQ | v3.0→v3.0 | 198→198 | 0 | 0 | 0 | 0 | 198 | ok |
| EmbodiedSWE/pen_holder_franka_osc.jointpos_15hz_20260907 | v3.0→v3.0 | 600→600 | 0 | 0 | 0 | 0 | 600 | ok |
| ethanCSL/openarm_pringles_lerobot_real_to_sim_10_3cam_v03_loose | v3.0→v3.0 | 159→138 | 0 | 21 | 138 | 0 | 0 | CHANGED |
| eunjuri/baseball_img_tactile | v2.1→v2.1 | 85→85 | 0 | 0 | 0 | 0 | 85 | ok |
| FT-LLM-2026-RAMEN/xarm_push_medium | v3.0→v3.0 | 800→800 | 0 | 0 | 0 | 0 | 800 | ok |
| fysical/rollout_pi05expertema_S012_seed3_20261008_101202 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| fysical/rollout_smolvla_S200_seed0_20260929_161631 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| grahamwichhh/HIL_1_v7_episode_5_only | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| Greynar/eval_act_PermaBotLabo-FallenPlant_LimitCase | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| Hailey-5-2026/rollout_eval_div120_aug4_r256_43k_glue_rtc_20261224_162336 | v3.0→v3.0 | 19→19 | 0 | 0 | 0 | 0 | 19 | ok |
| haoo27/eval_blue_200_1 | v3.0→v3.0 | 50→7 | 0 | 43 | 7 | 0 | 0 | CHANGED |
| haoxiangpeng/record-test_20260803_145502 | v3.0→v3.0 | 50→50 | 0 | 0 | 0 | 0 | 50 | ok |
| haydendoo/so101_pickup_20261006_130837 | v3.0→v3.0 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| hk2k1/eval_act_merged_all24_step50000_same_pos_014 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| huzheyuan/yam3lego_whole_round2 | v2.1→v2.1 | 12→12 | 0 | 0 | 0 | 0 | 12 | ok |
| jasmine-ss/so100_test | v2.1→v2.1 | 10→30 | 20 | 0 | 0 | 0 | 10 | ok |
| jclinton1/gem_stack_blocks_three_20260615_114905 | v3.0→v3.0 | 48→312 | 264 | 0 | 0 | 0 | 48 | ok |
| jogarulfop/rollout_2026-07-08_shakeitup_diff_duration_v3_10kHz_nfft_1024_20260708_172111 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| Jon8a/verde_real_20261121_234733 | v3.0→v3.0 | 100→100 | 0 | 0 | 0 | 0 | 100 | ok |
| JosiahB5363/record-100ep_boardtest_20260727_200119 | v3.0→v3.0 | 87→100 | 13 | 0 | 0 | 0 | 87 | ok |
| junshin02/rollout_steps57k_0824_131550_20260824_131624 | v3.0→v3.0 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| jyLee0111/omy_f3m_motor_feedback_mim_v3_toy_sponge_c | v2.1→v2.1 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| k-chan-l/rollout_dice_color_sort_dagger | v3.0→v3.0 | 20→20 | 0 | 0 | 0 | 0 | 20 | ok |
| kavin734/twohandedsortv2 | v3.0→v3.0 | 199→199 | 0 | 0 | 0 | 0 | 199 | ok |
| komokomo7/eval_act_no_camera_20260716_131714 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| KS325/only-drawer | v3.0→v3.0 | 30→60 | 30 | 0 | 0 | 0 | 30 | ok |
| kwquqqing/_20260513_203615 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| KyanV/record-test_20260611_144957 | v3.0→v3.0 | 50→50 | 0 | 0 | 0 | 0 | 50 | ok |
| latentforce/pick_orange_ball_1_5_mix | v3.0→v3.0 | 54→54 | 0 | 0 | 0 | 0 | 54 | ok |
| legion1581/sclab-so101-2 | v2.1→v2.1 | 16→16 | 0 | 0 | 0 | 0 | 16 | ok |
| makermods/maniskill_50ep_so101_blue_cube_orange_tray_20260812_131142 | v3.0→v3.0 | 50→50 | 0 | 0 | 0 | 0 | 50 | ok |
| masato-ka/lerobot-record-force-test_20260822_163839 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| maskjp/base4-mobile-cup-v4-BC | v3.0→v3.0 | 20→20 | 0 | 0 | 0 | 0 | 20 | ok |
| mertkirgil/so101_cube_cotrain_v1 | v3.0→v3.0 | 81→81 | 0 | 0 | 0 | 0 | 81 | ok |
| Mia0617/pick_and_place_20260606_234521 | v3.0→v3.0 | 2→2 | 0 | 0 | 0 | 0 | 2 | ok |
| mimiminsoo/spam_neck_0809_L | v3.0→v3.0 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| mingshine/so101_level1 | v2.1→v3.0 | 1→20 | 19 | 0 | 1 | 0 | 0 | CHANGED |
| minhphilai/pick_place_state_only | v3.0→v3.0 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| Morris0401/toyblocks-l0-40 | v3.0→v3.0 | 40→40 | 0 | 0 | 0 | 0 | 40 | ok |
| MrPsarik/rollout_SortToy_20260527_143413_20260612_160753 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| naavox/79west-toys-aug17 | v3.0→v3.0 | 4→16 | 12 | 0 | 0 | 0 | 4 | ok |
| nguigz/2jeton2 | v3.0→v3.0 | 50→48 | 0 | 2 | 0 | 35 | 13 | ok |
| ngustj/rollout_pen_pick_place_hil_20260917_134525 | v3.0→v3.0 | 101→151 | 50 | 0 | 0 | 0 | 101 | ok |
| NONHUMAN-RESEARCH/yellow-towel-279-bi_piper_follower | v3.0→v3.0 | 279→279 | 0 | 0 | 0 | 0 | 279 | ok |
| nuntasha/omx_place_v4 | v3.0→v3.0 | 100→100 | 0 | 0 | 0 | 0 | 100 | ok |
| openrobobench/so101-cube3cm-into-box | v3.0→v3.0 | 50→50 | 0 | 0 | 0 | 0 | 50 | ok |
| padmavathi241/pick_and_place_v3_20261210_170448 | v3.0→v3.0 | 4→4 | 0 | 0 | 0 | 0 | 4 | ok |
| pandaritrl/eval_record-test1 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| panPanYizhen/rollout_act_A_own_scratch_r0_20261026_140551 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| peerlesssa/so100_test-1 | v2.1→v2.1 | 2→12 | 10 | 0 | 2 | 0 | 0 | CHANGED |
| peterrolfes/so101_grab_the_screw_SEE_GREEN | v2.1→v2.1 | 10→120 | 110 | 0 | 0 | 0 | 10 | ok |
| Priyakarna/yellow_cube_pickup_bin_a_20260901_123351 | v3.0→v3.0 | 18→18 | 0 | 0 | 0 | 0 | 18 | ok |
| RADTEAM/sim_test_updated_cams | v3.0→v3.0 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| rbtrprjkt/rollout_act_16mm-bar-install_20261029_230151 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| robotnana/cube-plate-red-6 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| robovif/block_build-bridge | v3.0→v3.0 | 1793→1793 | 0 | 0 | 0 | 0 | 1793 | ok |
| rogation/libero10-action-noise-s10-c0-h264 | v3.0→v3.0 | 379→379 | 0 | 0 | 0 | 0 | 379 | ok |
| RWR-Imitate/rubiks-foundationpose | v3.0→v3.0 | 96→96 | 0 | 0 | 0 | 0 | 96 | ok |
| sage0316/pick_3objects_v2 | v3.0→v3.0 | 156→156 | 0 | 0 | 0 | 0 | 156 | ok |
| salilpn/so101_green_block_to_white_square_20260924_010119 | v3.0→v3.0 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| serdarbahar/task_exp_simulation_test_5 | v3.0→v3.0 | 60→60 | 0 | 0 | 0 | 0 | 60 | ok |
| seriintan/rollout_evo1_stacked_objects_20260930_144231 | v3.0→v3.0 | 30→30 | 0 | 0 | 0 | 0 | 30 | ok |
| shanuka15/so101_red_cube_50episodes_new_20260903_132536 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| shilpitha-03/rollout_eval_act40k_te | v3.0→v3.0 | 25→25 | 0 | 0 | 0 | 0 | 25 | ok |
| shuren2/Transfer_20260821_145831 | v3.0→v3.0 | 35→35 | 0 | 0 | 0 | 0 | 35 | ok |
| siruku6/reverse_lerobot_v2 | v3.0→v3.0 | 397→397 | 0 | 0 | 0 | 0 | 397 | ok |
| snkdjn/quest3_franka_dualcam_test_0051 | v2.1→v2.1 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| snkdjn/quest3_franka_dualcam_test_0112 | v2.1→v2.1 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| Sounderya/rollout_koch_pickplace_v1_20260608_203933 | v3.0→v3.0 | 2→2 | 0 | 0 | 0 | 0 | 2 | ok |
| ssabats/object-dropping-cube-with-book_20260921_145347 | v3.0→v3.0 | 20→20 | 0 | 0 | 0 | 0 | 20 | ok |
| suhrudhsarathy/franka_sim_gear_assembly | v3.0→v3.0 | 500→500 | 0 | 0 | 0 | 0 | 500 | ok |
| taeyoungss/eval_SmolVla_grabV1 | v3.0→v3.0 | 3→3 | 0 | 0 | 3 | 0 | 0 | CHANGED |
| Thomison/dim_138_20260817_143741 | v3.0→v3.0 | 10→10 | 0 | 0 | 0 | 0 | 10 | ok |
| unitreerobotics/G1_WBT_SMPL_Brainco_Pick_Up_Rubbish_On_Toilet_Floor_And_Throw_Into_Trash_Can | v3.0→v3.0 | 70→70 | 0 | 0 | 0 | 0 | 70 | ok |
| VEXAutoSort/gear_v3 | v3.0→v3.0 | 200→200 | 0 | 0 | 0 | 0 | 200 | ok |
| VibeCuisine/cucumber-peel-iter1-test0721-v1-trim | v3.0→v3.0 | 86→86 | 0 | 0 | 0 | 0 | 86 | ok |
| villekuosmanen/busybox_turn_knob_to_2_cell_3 | v3.0→v3.0 | 2→2 | 0 | 0 | 0 | 0 | 2 | ok |
| villekuosmanen/eval_debug_task_cell_3_09h05m_26-jun-2026 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| wlsgn1217/record-test0 | v3.0→v3.0 | 2→2 | 0 | 0 | 2 | 0 | 0 | CHANGED |
| Xaflas/garbi_V1.0.0 | v3.0→v3.0 | 107→107 | 0 | 0 | 0 | 0 | 107 | ok |
| xsatvik/eval_cube_dc_e1 | v2.1→v2.1 | 5→5 | 0 | 0 | 0 | 0 | 5 | ok |
| YERI84/omx_bimanual_TEST_LL_ | v2.1→v2.1 | 20→20 | 0 | 0 | 0 | 0 | 20 | ok |
| yj678/eval_right_pick_place_test_final_v3 | v3.0→v3.0 | 1→1 | 0 | 0 | 0 | 0 | 1 | ok |
| yousha-dd/so101_duster_pickplace_20260702_181230 | v3.0→v3.0 | 64→64 | 0 | 0 | 0 | 0 | 64 | ok |
| zwan1003/pickplace_leftright_sim_100ep | v3.0→v3.0 | 100→100 | 0 | 0 | 0 | 0 | 100 | ok |

Raw per-dataset records (including revision SHAs and skip reasons): `revision-study-work/results.jsonl`. Study script: `revision-study-work/study.py`.
