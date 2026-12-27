---
id: DOC-2
title: Backend API review coverage and finding index
---

TASK-15721 tracks the backend API audit at `6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2`. File numbers refer to [the immutable manifest](backend-api-audit-6fb5d1cb-manifest.md). [Shared behavior and contract comparisons](backend-api-audit-6fb5d1cb-shared-behavior.md) document the cross-module review.

**2,839 of 2,839 production files reviewed.** 2,512 findings map to 2,475 distinct verified Backlog tasks. Every actionable finding has a verified task ID. The ledger keeps one billing reachability question open for independent confirmation.

This review examined the backend at the pinned commit. The pull request carries its findings onto a newer dev branch. Recheck a finding against the current implementation before scheduling a fix. The audit moved from local number 12028 to TASK-15721 because dev already assigned the earlier number to an RPG task. Each finding keeps its original child suffix.

The records follow [ADR-059](../../Docs/ADR/059-backlog-py-task-editor-cutover.md) for editing and [ADR-084](../../Docs/ADR/084-backlog-task-ids-unique-checked-on-every-pr.md) for ID uniqueness. This records-only change requires no new architecture decision.

## Feature coverage

The priority columns count distinct verified tasks once, under the first identifiable source feature of their canonical finding. Pending counts exclude grouped aliases whose canonical task is also pending.

| Feature | Reviewed / total | High | Medium | Low | Pending canonical | Next file ID |
|---|---:|---:|---:|---:|---:|---:|
| Agents, tools and sandbox | 168 / 168 | 61 | 48 | 0 | 0 | — |
| Audio, speech and voices | 104 / 104 | 62 | 73 | 1 | 0 | — |
| Chat, characters, prompts and persona | 330 / 330 | 167 | 291 | 21 | 0 | — |
| Database, storage and files | 274 / 274 | 97 | 88 | 0 | 0 | — |
| Evaluations | 91 / 91 | 55 | 49 | 0 | 0 | — |
| Identity, permissions, governance and billing | 185 / 185 | 65 | 43 | 1 | 0 | — |
| Integrations, notifications and watchlists | 58 / 58 | 23 | 31 | 1 | 0 | — |
| Jobs, schedules and workflows | 183 / 183 | 76 | 62 | 3 | 0 | — |
| Knowledge, learning and workspaces | 165 / 165 | 69 | 106 | 13 | 0 | — |
| MCP | 199 / 199 | 26 | 78 | 3 | 0 | — |
| Media, ingestion and documents | 229 / 229 | 89 | 106 | 5 | 0 | — |
| Operations and shared infrastructure | 499 / 499 | 166 | 149 | 6 | 0 | — |
| Research, retrieval and embeddings | 290 / 290 | 142 | 147 | 4 | 0 | — |
| Visual novels | 64 / 64 | 21 | 25 | 2 | 0 | — |

## Progress and exact reviewed batches

The initial tracker checkpoint covered 427 distinct files. The second reached 760 and recorded 727 shared interface or helper entries. The pinned router and utility checks passed 239 tests. The shared inventory also records intentional differences in pagination, exception handling and storage reads.

A later implementation checkpoint recorded 2,833 files. The current union includes the following fully examined batches.

Each range is inclusive. Overlapping reviews contribute once to the feature total. Declaration-only packages were checked in full. Import facades were checked against their first-party targets and public names.

**Declarations (89 files)**
21, 166, 176, 199–200, 308, 376, 423, 450, 499, 616–617, 629, 667, 672, 681, 686, 690, 806, 874, 880, 888, 971, 1019, 1050, 1151, 1159, 1213, 1217–1218, 1248, 1270–1271, 1338, 1340, 1353, 1367, 1369, 1422, 1426, 1443, 1451, 1454, 1477, 1480, 1482, 1497, 1504, 1517, 1691, 1702, 1707, 1710, 1753, 1791, 1813, 1854, 1924, 1956, 2039–2040, 2046–2047, 2058, 2084, 2110, 2130, 2159, 2206, 2208, 2217, 2219, 2246, 2248, 2253, 2268, 2288, 2340, 2356, 2359, 2362, 2476, 2497, 2500, 2531, 2760–2761, 2772, 2781

**Import facades (113 files)**
25, 62, 69, 73, 85, 98, 101, 460, 620–621, 636, 651, 712, 741, 785, 789, 813, 831, 851, 870, 923, 948, 952, 968, 1022, 1040, 1064, 1066–1067, 1076, 1150, 1165, 1190, 1245, 1255, 1297, 1323, 1361, 1384, 1415, 1445, 1468, 1539, 1584, 1587, 1592, 1594–1595, 1606, 1613, 1619–1622, 1624, 1666, 1675, 1699, 1715, 1720, 1723, 1771, 1782, 1820, 1832, 1918, 1925, 1928, 1933, 1947, 1958, 1975, 1982, 2021, 2027–2029, 2042, 2083, 2090, 2114, 2120, 2135, 2144, 2161, 2210, 2212, 2280, 2302, 2320, 2322, 2324, 2332, 2369, 2381, 2384, 2386, 2393, 2398, 2405, 2413, 2418, 2421, 2431, 2434, 2439, 2443, 2447, 2455, 2460, 2463, 2520, 2750

**Router and shared utilities (40 files)**
4, 6, 24, 180, 197, 201–202, 287, 398, 450, 452, 455, 457–459, 543, 590, 604, 606–607, 610–612, 616, 619, 676, 749, 803, 1506, 1819, 1978, 2010, 2270, 2278, 2311, 2370, 2517, 2603, 2777, 2782

**Jobs and storage (1,105 files)**
1–19, 22–23, 109–110, 120–136, 143–168, 170, 174, 176, 178, 195–197, 199–201, 205–217, 219–222, 224–238, 255, 275, 277–278, 300, 303, 335, 358–359, 361–362, 373, 396–399, 401–403, 411–418, 420, 423–424, 426–427, 451, 453–454, 456, 460–463, 465–466, 475, 482, 495, 499, 513, 516, 531–532, 567–568, 571, 575, 578–579, 582, 584–585, 597, 605, 608–609, 614–615, 617, 666, 686–689, 691–711, 713–723, 725–740, 742–753, 755–757, 759–764, 766–784, 786–788, 790–804, 843, 874, 877, 880–884, 886–889, 980–982, 984–1035, 1037–1038, 1040–1069, 1071, 1074–1128, 1130–1144, 1146, 1148–1156, 1158–1212, 1338–1346, 1348–1352, 1361–1366, 1384–1389, 1482–1494, 1579–1582, 1682–1705, 1782–1788, 1814, 1924, 1958–2045, 2047–2060, 2063–2081, 2083–2089, 2104–2110, 2112–2113, 2129–2135, 2137–2138, 2140–2148, 2150–2158, 2217–2218, 2247–2274, 2277, 2279, 2281, 2340–2355, 2500–2503, 2505–2506, 2508, 2510–2513, 2515–2532, 2534–2549, 2551–2585, 2588–2590, 2592–2593, 2595–2615, 2635–2641, 2643–2645, 2648–2651, 2654–2740, 2745, 2747–2748, 2750–2755, 2760–2839

**Media and retrieval (1,168 files)**
20, 24, 26–61, 63–68, 70–72, 74–84, 86–97, 99–100, 102–108, 168, 171, 175, 177, 179, 182–184, 186, 188–192, 196, 198, 203–204, 239–254, 256–260, 263–264, 271–274, 279–299, 302, 304–307, 309–318, 321–334, 336–357, 367–372, 375, 387–389, 392–394, 400, 404–409, 421–422, 425, 428–436, 438–442, 464, 467–474, 489–493, 496–498, 500–512, 515, 517–520, 523–529, 538–542, 544, 547, 557–558, 560–561, 563–565, 569–570, 572–573, 580–581, 583, 586–593, 595–596, 598–599, 613, 618, 622–628, 630–635, 637–650, 652–656, 658–665, 668–685, 758, 890–970, 972, 1070, 1072–1073, 1107, 1129, 1145, 1157, 1214–1322, 1324–1337, 1347, 1367–1383, 1390–1479, 1481, 1496, 1583, 1585–1586, 1588–1591, 1593, 1596–1605, 1607–1612, 1614–1618, 1623, 1625–1627, 1630–1635, 1637–1639, 1641–1643, 1647–1659, 1661–1665, 1667–1674, 1676–1681, 1721–1722, 1832–1923, 1928–1955, 2046, 2061–2062, 2104, 2106, 2109, 2111, 2159–2216, 2219–2245, 2275, 2282–2287, 2289–2301, 2303–2319, 2321, 2323, 2325–2331, 2357–2361, 2363–2368, 2370–2380, 2382–2383, 2385, 2387–2392, 2394–2404, 2406–2412, 2414–2420, 2422–2430, 2432–2433, 2435–2454, 2456–2459, 2461–2462, 2464–2475, 2504, 2507, 2509, 2514, 2533, 2586–2587, 2591, 2594, 2616–2632, 2634, 2642, 2652–2653, 2743–2744, 2746, 2749, 2759

**Knowledge and chat (501 files)**
111–119, 137–142, 169, 172–173, 180–181, 185, 187, 193–194, 218, 223, 261–262, 265–270, 276, 301, 308, 319–320, 360, 363–366, 374, 376–386, 390–391, 395, 410, 419, 437, 443–449, 476–481, 483–488, 494, 514, 521–522, 530, 533–537, 545–546, 548–556, 559, 562, 566, 574, 576–577, 594, 600–603, 612, 657, 724, 754, 765, 805–842, 844–873, 875–876, 878–879, 885, 971, 973–979, 983, 1036, 1039, 1147, 1213, 1353–1360, 1495, 1497–1578, 1628–1629, 1636, 1640, 1644–1646, 1660, 1706–1719, 1723–1781, 1789–1813, 1815–1831, 1925–1927, 1956–1957, 2082, 2090–2103, 2114–2128, 2136, 2139, 2149, 2276, 2332–2339, 2476–2499, 2550, 2633, 2646–2647, 2650–2651, 2720, 2741–2742, 2756–2758

## Review and filing checkpoints

| Specialist batch | Findings | Linked to verified tasks | Pending | Leads | Example verified task |
|---|---:|---:|---:|---:|---|
| Router and shared utilities | 11 | 11 | 0 | 0 | [TASK-15721.1](../tasks/task-15721.1%20-%20Page-VN-generation-history-in-the-database-before-decoding-revisions.md) |
| Jobs and storage | 846 | 845 | 0 | 1 | [TASK-15721.1001](../tasks/task-15721.1001%20-%20Defer-quota-rejected-Prompt-Studio-jobs-so-other-owners-can-run.md) |
| Media and retrieval | 1016 | 1016 | 0 | 0 | [TASK-15721.2001](../tasks/task-15721.2001%20-%20Validate-reading-positions-before-overwriting-saved-progress.md) |
| Knowledge and chat | 640 | 640 | 0 | 0 | [TASK-15721.3001](../tasks/task-15721.3001%20-%20Batch-note-summaries-and-projections-when-listing-note-tasks.md) |

| Snapshot in order | Files reviewed | Distinct verified tasks | Findings pending |
|---:|---:|---:|---:|
| 1 | 2833 | 59 | 2395 |
| 2 | 2838 | 155 | 2333 |
| 3 | 2839 | 1595 | 889 |
| 4 | 2839 | 2475 | 0 |

## Verified task index

Each child suffix below expands to `TASK-15721.<suffix>`. Ranges include every suffix between their endpoints. The task's title, audited source, correction and regression criteria give its individual finding. Historical task IDs appear in full.

- **Agents, tools and sandbox**  child suffixes 1086–1087, 1094, 1099–1101, 1106–1108, 1164, 1267, 1687–1733, 1753–1759, 1764, 1815–1820, 2942–2946, 2948–2975, 2977–2979, 13031
- **Audio, speech and voices**  child suffixes 10, 1140, 1151, 1195–1196, 1208, 1251–1256, 1653, 2024, 2026, 2103, 2113–2124, 2257–2259, 2263–2285, 2313, 2316–2324, 2339, 2352–2355, 2358–2363, 2524–2541, 2550–2551, 2710–2721, 2726–2727, 2736–2737, 2753, 3025, 3028, 3395–3404, 3406–3416; [TASK-12791](../tasks/task-12791%20-%20Fix-TTS-module-review-findings.md)
- **Chat, characters, prompts and persona**  child suffixes 6, 9, 11, 1001, 1062–1063, 1130–1131, 1179, 1200, 1210, 1273, 1275, 1286, 1309, 1355–1356, 1359–1361, 1363, 1367, 1369, 1397, 1400–1401, 1441, 1444, 1449, 1452, 1606, 1623–1624, 1628, 1821–1829, 2059, 2064, 3036–3037, 3084–3085, 3131–3149, 3151–3153, 3155–3162, 3165–3182, 3184–3198, 3200–3221, 3223–3240, 3242–3262, 3312–3314, 3317–3318, 3320, 3322–3331, 3336–3358, 3361–3387, 3391–3392, 3394, 3417–3469, 3471–3472, 3474–3491, 3493–3506, 3509–3560, 3566–3591, 3604–3620, 3636–3637, 3639–3640, 4001, 4003–4010, 4020–4026, 4101–4131, 13026–13029
- **Database, storage and files**  child suffixes 1029–1031, 1034–1035, 1037–1038, 1041–1042, 1049, 1057–1061, 1064–1078, 1085, 1093, 1102–1105, 1132–1136, 1138–1139, 1142, 1144–1148, 1152–1153, 1156–1163, 1165, 1168, 1184–1185, 1187, 1189–1190, 1204–1206, 1209, 1211–1215, 1217, 1233–1234, 1268, 1270, 1272, 1274, 1279, 1281, 1308, 1310, 1314–1315, 1320–1325, 1342–1343, 1345–1349, 1352, 1354, 1357–1358, 1362, 1364–1366, 1368, 1371, 1373, 1383, 1385, 1390–1396, 1398–1399, 1402, 1404–1407, 1412–1416, 1420–1421, 1423–1425, 1428–1429, 1431–1433, 1435–1438, 1440, 1442–1443, 1446–1448, 1455, 1777, 1792, 2013, 2193, 2640–2650, 2833, 2947, 3031, 3044–3045, 3199, 3222, 3241, 3388–3390, 3393, 3405, 3600, 4002, 13030
- **Evaluations**  child suffixes 1181–1182, 1197, 1370, 1372, 1374, 2094, 2096, 2100–2101, 2176–2192, 2194–2196, 2205, 2286–2291, 2300–2305, 2342–2351, 2417, 2419–2423, 2468, 2485–2498, 2514–2523, 2552–2559, 2561–2564, 2576, 2665, 2747–2750, 2755, 3150
- **Identity, permissions, governance and billing**  child suffixes 1039–1040, 1216, 1284, 1326, 1384, 1386, 1529, 1582, 1585, 1651, 1734–1752, 1760–1763, 1765–1774, 1776, 1778, 1781–1784, 1786–1789, 1793–1797, 1799–1802, 1804–1814, 2610, 2910, 2912–2918, 2920–2941, 3068, 3562–3563, 3565
- **Integrations, notifications and watchlists**  child suffixes 1128, 1143, 1167, 1188, 1257, 1259, 1262–1266, 1350, 1422, 1426–1427, 1430, 1490–1492, 1494, 1500–1501, 1504–1513, 1779, 2069–2070, 2598, 2603, 2605, 2611, 2615, 2617, 2868–2871, 2881–2882, 2885–2886, 2888–2889, 3267–3268, 3270–3271
- **Jobs, schedules and workflows**  child suffixes 1002–1007, 1009–1010, 1015–1022, 1024, 1026, 1028, 1079–1084, 1088, 1090–1092, 1095–1098, 1114–1119, 1127, 1269, 1271, 1285, 1287–1307, 1311–1313, 1318, 1353, 1408–1411, 1417–1419, 1457–1469, 2043, 2151–2169, 2890–2905, 2907–2909, 3024, 3027, 3029, 3040, 3042–3043, 3054, 3332–3335, 3507–3508
- **Knowledge, learning and workspaces**  child suffixes 5, 1120–1122, 1124–1125, 1141, 1198–1199, 1316–1317, 1344, 1351, 1389, 1434, 1439, 1450–1451, 1453–1454, 1493, 1502–1503, 2001, 2014, 2063, 2065, 2872–2880, 2883–2884, 3001–3014, 3017, 3019–3023, 3030, 3034–3035, 3038–3039, 3047–3050, 3052–3053, 3055–3058, 3071–3083, 3086–3099, 3101–3107, 3109–3113, 3115–3130, 3263–3266, 3269, 3272–3281, 3283–3296, 3298–3311, 3592–3599, 3601–3603, 13024, 13032; [TASK-2422](../tasks/task-2422%20-%20Fix-Notes_Tasks-review-findings.md); [TASK-9932](../tasks/task-9932%20-%20Harden-Notes-module-review-findings.md); [TASK-9940](../tasks/task-9940%20-%20Harden-StudySuggestions-review-findings.md); [TASK-10003](../tasks/task-10003%20-%20Harden-Flashcards-core-review-findings.md)
- **MCP**  child suffixes 4, 1790–1791, 2624–2637, 2791–2832, 2835–2843, 2845–2854, 2856–2867, 2976, 3046, 3621–3635
- **Media, ingestion and documents**  child suffixes 1008, 1011–1014, 1032, 1123, 1149–1150, 1154, 1194, 1202–1203, 1456, 2002–2004, 2011, 2027–2031, 2035–2042, 2044–2047, 2049–2058, 2060–2062, 2066–2068, 2071–2092, 2098, 2102, 2125–2131, 2198–2204, 2206–2228, 2260–2262, 2306–2307, 2309–2312, 2314–2315, 2330, 2333, 2337, 2397–2416, 2499–2513, 2542–2549, 2577, 2586–2597, 2638–2639, 2722–2725, 2728–2735, 2752, 2754, 3032, 3492
- **Operations and shared infrastructure**  child suffixes 3, 7–8, 1036, 1043–1048, 1050–1056, 1089, 1109–1113, 1126, 1129, 1155, 1169–1178, 1180, 1183, 1186, 1191–1193, 1201, 1207, 1218–1232, 1235–1250, 1260, 1319, 1327–1341, 1387–1388, 1470–1489, 1495–1499, 1514–1528, 1530–1546, 1548–1581, 1583–1584, 1586–1605, 1607–1622, 1625–1627, 1629–1650, 1652, 1654–1658, 1660–1666, 1668–1686, 1775, 1780, 1798, 1803, 2048, 2197, 2308, 2338, 2454–2455, 2458, 2460, 2565, 2664, 2700, 2911, 3026, 3059–3067, 3069–3070, 3183, 3282, 3315–3316, 3319, 3321, 3359–3360, 3470, 3473, 3561, 3564, 3638
- **Research, retrieval and embeddings**  child suffixes 1137, 1166, 1258, 1261, 1282–1283, 2006, 2008–2010, 2012, 2015–2022, 2093, 2095, 2097, 2099, 2104–2112, 2132–2150, 2170–2175, 2229–2233, 2235–2248, 2250–2256, 2292–2299, 2325–2329, 2331–2332, 2334–2336, 2340–2341, 2364–2365, 2367–2396, 2418, 2424–2453, 2456–2457, 2459, 2461–2462, 2464–2467, 2469–2484, 2566–2575, 2578–2581, 2583–2585, 2599–2602, 2604, 2606–2607, 2609, 2612–2614, 2616, 2618–2623, 2651–2663, 2666–2687, 2689–2699, 2701–2709, 2738–2746, 2751, 3163–3164
- **Visual novels**  child suffixes 1–2, 1276–1278, 1280, 1376–1382, 1403, 2756, 2758–2790

## Recommended implementation order

The ordering reflects user-data isolation, durable data integrity, and execution recovery. It includes issues with verified high-priority task records in this snapshot.

1. Require recoverable server data before a client can delete its only workspace copy. [TASK-15721.3055](../tasks/task-15721.3055%20-%20Require-recoverable-workspace-data-before-authorizing-legacy-deletion.md)
2. Protect destination workflows and the selected owner when importing to PostgreSQL. [TASK-15721.1204](../tasks/task-15721.1204%20-%20Preserve-existing-workflows-on-scoped-or-failed-SQLite-to-PostgreSQL-migration.md)
3. Preserve earlier audit history if an evaluation migration fails its verification. [TASK-15721.1185](../tasks/task-15721.1185%20-%20Preserve-existing-audit-history-when-evaluation-audit-schema-verification-fails.md)
4. Scope retries to the job owner before using an existing result. [TASK-15721.1006](../tasks/task-15721.1006%20-%20Scope-Jobs-idempotency-to-its-owner-on-SQLite-and-PostgreSQL.md)
5. Bind search and vector collection access to the same authenticated owner. [TASK-15721.2556](../tasks/task-15721.2556%20-%20Propagate-the-recipe-owner-into-live-RAG-vector-retrieval.md)
6. Include committed SQLite results still in the write-ahead log when taking a backup. [TASK-15721.1191](../tasks/task-15721.1191%20-%20Snapshot-committed-evaluation-results-when-backing-up-a-live-SQLite-store.md)
7. Keep the authenticated notes tenant independent of the voice or worker client label. [TASK-15721.1824](../tasks/task-15721.1824%20-%20Bind-cached-ChaChaNotes-tenant-identity-independently-of-worker-and-sync-client-labels.md)
8. Prevent durable job payloads from persisting credentials against configured policy. [TASK-15721.1003](../tasks/task-15721.1003%20-%20Enforce-Jobs-payload-secret-rejection-before-persistence.md)
9. Commit each SQLite schema change together with its version marker. [TASK-15721.1792](../tasks/task-15721.1792%20-%20Commit-each-SQLite-AuthNZ-migration-together-with-its-version-marker.md)
10. Reject results from workers that have lost their lease. [TASK-15721.1019](../tasks/task-15721.1019%20-%20Fence-Scheduler-completion-and-retry-with-the-acquired-lease.md)
11. Protect existing indexed media when a model changes its vector dimensions. [TASK-15721.2006](../tasks/task-15721.2006%20-%20Keep-existing-media-vectors-when-an-embedding-model-changes-dimensions.md)
12. Recover interrupted sandbox execution without losing durable run state. [TASK-15721.1718](../tasks/task-15721.1718%20-%20Recover-Sandbox-queued-runs-and-expirations-after-process-restart.md)
13. Keep student turns and generated responses consistent across interrupted writes. [TASK-15721.3019](../tasks/task-15721.3019%20-%20Persist-study-assistant-message-pairs-atomically-across-flashcards-and-quizzes.md)
14. Restore PostgreSQL Scheduler cold startup and schema initialization. [TASK-15721.1015](../tasks/task-15721.1015%20-%20Restore-PostgreSQL-Scheduler-startup-and-repeatable-schema-initialization.md)

## Grouped and existing findings

These additional callers, symptoms and earlier fixes share the canonical work listed below. A pending canonical target carries no task-ID credit in this snapshot.

- Preserve shared A/B vector collections when legacy PostgreSQL returns JSONB — [TASK-15721.2419](../tasks/task-15721.2419%20-%20Release-reused-A-B-embeddings-after-their-last-reference-disappears.md).
- Perform Prompt Studio test-case admission with a narrow atomic count — [TASK-15721.3191](../tasks/task-15721.3191%20-%20Enforce-Prompt-Studio-project-test-case-capacity-on-every-import-path.md).
- Enforce exact case-insensitive MCP catalog name uniqueness per scope — [TASK-15721.1341](../tasks/task-15721.1341%20-%20Enforce-case-insensitive-catalog-name-uniqueness-in-the-exact-selected-scope.md).
- Expire inactive client buckets in provider credential validation — [TASK-15721.8](../tasks/task-15721.8%20-%20Release-inactive-keys-from-process-local-API-rate-limiters.md).
- Record each compliance email delivery once and mark successful sends accurately — [TASK-15721.1536](../tasks/task-15721.1536%20-%20Record-one-compliance-report-delivery-result-per-attempt.md).
- Limit latest-version metadata lookups to the requested media page — [TASK-15721.1075](../tasks/task-15721.1075%20-%20Fetch-latest-source-metadata-only-for-the-requested-media-page.md).
- Read the actual embedding service in the admin dependencies check — [TASK-15721.1540](../tasks/task-15721.1540%20-%20Use-the-available-embeddings-accessor-in-admin-dependency-health.md).
- Build and preserve native Chroma filter expressions for compound Kanban search — [TASK-15721.1190](../tasks/task-15721.1190%20-%20Preserve-combined-board-and-priority-predicates-in-Kanban-vector-searches.md).
- Reserve shared half-open circuit probes throughout streaming speech — [TASK-15721.3085](../tasks/task-15721.3085%20-%20Enforce-the-configured-half-open-probe-limit-when-chat-dispatches-upstream-calls.md).
- Read native Chroma embedding arrays during claims cluster rebuilds — [TASK-15721.1180](../tasks/task-15721.1180%20-%20Read-native-Chroma-embedding-matrices-consistently-in-startup-claims-and-vector-copy.md).
- Honor an explicit lexical-only blend in hybrid evaluation runs — [TASK-15721.2100](../tasks/task-15721.2100%20-%20Use-the-evaluated-arm-s-query-embeddings-and-exact-weights-in-hybrid-A-B-retrieval.md).
- Give notes and clip attachments a collision-resistant shared storage key — [TASK-15721.3047](../tasks/task-15721.3047%20-%20Use-one-collision-resistant-attachment-directory-key-for-Notes-and-Web-Clipper.md).
- Retain the last ordered label action while coalescing Gmail history — [TASK-15721.1261](../tasks/task-15721.1261%20-%20Apply-Gmail-history-events-in-order-across-page-boundaries.md).
- Normalize Chroma embedding matrices before testing for missing copy data — [TASK-15721.1180](../tasks/task-15721.1180%20-%20Read-native-Chroma-embedding-matrices-consistently-in-startup-claims-and-vector-copy.md).
- Remove incomplete VN export archives after final validation errors — [TASK-15721.3218](../tasks/task-15721.3218%20-%20Remove-failed-persona-visual-export-artifacts-after-final-verification.md).
- Preserve conversation speakers and page boundaries when generating MCP slides — [TASK-15721.3300](../tasks/task-15721.3300%20-%20Avoid-silently-omitting-later-messages-from-chat-based-slide-generation.md).
- Use backend-compatible active flags for MCP catalogue discovery — [TASK-15721.1546](../tasks/task-15721.1546%20-%20Preserve-disabled-MCP-catalog-status-in-SQLite-discovery.md).
- Decode bounded inline sandbox file content once per MCP invocation — [TASK-15721.1817](../tasks/task-15721.1817%20-%20Bound-and-decode-inline-Sandbox-files-once-for-REST-and-MCP-requests.md).
- Export every matching Watchlist RSS source beyond the 10,000-row prefix — [TASK-15721.1506](../tasks/task-15721.1506%20-%20Export-all-selected-feed-subscriptions-to-OPML.md).
- Normalize PostgreSQL and SQLite job timestamps before SLA comparisons — [TASK-15721.1296](../tasks/task-15721.1296%20-%20Use-compatible-UTC-timestamps-for-PostgreSQL-Jobs-duration-policies.md).
- Upsert each global sharing configuration key into one durable row — [TASK-15721.1766](../tasks/task-15721.1766%20-%20Store-one-global-sharing-configuration-row-per-key.md).
- Use a backend-aware, read-only health check for cached ChaChaNotes handles — [TASK-15721.1821](../tasks/task-15721.1821%20-%20Probe-the-effective-ChaChaNotes-backend-without-reconfiguring-request-connections.md).
- Coalesce default-character initialization instead of enqueuing it on every notes request — [TASK-15721.1822](../tasks/task-15721.1822%20-%20Coalesce-default-character-initialization-across-warm-ChaChaNotes-requests.md).
- Preserve each ChaChaNotes caller's sync attribution when sharing a per-user cache — [TASK-15721.1824](../tasks/task-15721.1824%20-%20Bind-cached-ChaChaNotes-tenant-identity-independently-of-worker-and-sync-client-labels.md).
- Keep ChaChaNotes initialization owned until the underlying worker actually finishes — [TASK-15721.1823](../tasks/task-15721.1823%20-%20Keep-timed-out-ChaChaNotes-initialization-owned-until-it-finishes.md).
- Commit conversation keyword replacement with its optimistic version update — [TASK-15721.3325](../tasks/task-15721.3325%20-%20Commit-conversation-keyword-changes-and-tag-watermark-together.md).
- Propagate cancellation from chat endpoint preflight and persistence — [TASK-15721.3382](../tasks/task-15721.3382%20-%20Propagate-request-cancellation-during-nonstream-chat-safety-checks.md).
- Persist both sides of a flashcard study assistant turn atomically — [TASK-15721.3019](../tasks/task-15721.3019%20-%20Persist-study-assistant-message-pairs-atomically-across-flashcards-and-quizzes.md).
- Reconcile derived knowledge cards atomically while preserving surviving card IDs — [TASK-15721.1309](../tasks/task-15721.1309%20-%20Replace-derived-companion-cards-atomically-and-preserve-stable-card-IDs.md).
- Pass the authenticated owner to retrieval during RAG-based slide generation — [TASK-15721.2556](../tasks/task-15721.2556%20-%20Propagate-the-recipe-owner-into-live-RAG-vector-retrieval.md).
- Scope media embedding job idempotency to the media owner — [TASK-15721.1006](../tasks/task-15721.1006%20-%20Scope-Jobs-idempotency-to-its-owner-on-SQLite-and-PostgreSQL.md).
- Validate filesystem storage keys by path components — [TASK-15721.1029](../tasks/task-15721.1029%20-%20Enforce-filesystem-storage-root-membership-by-path-components.md).
- [TASK-12791](../tasks/task-12791%20-%20Fix-TTS-module-review-findings.md) covers Keep resolved provider credentials out of default TTS configuration exports. Verified pinned source still has defect. Local worktree diff already carries the completed remediation from 3be1825daf, which is outside the audited SHA. A second implementation task is unnecessary.
- Keep database credentials out of RAG analytics lifecycle logs — [TASK-15721.1020](../tasks/task-15721.1020%20-%20Keep-configured-database-credentials-out-of-Scheduler-lifecycle-logs.md).
- [TASK-10003](../tasks/task-10003%20-%20Harden-Flashcards-core-review-findings.md) covers Handle empty APKG exports predictably, Enforce APKG export media limits for inline images and audio, Ground study assistant replies in answers and recent thread context. The audited Git object still exhibits this behavior. Completed TASK-10003 implemented the relevant correction at 1acacdedb22f9b0809c95c99bebdbd0b4604b2a7, outside the audited commit ancestry. Its APKG helper/HTTP tests and study-assistant tests cover the corresponding contract. For empty APKG, the implemented contract is a controlled client error.
- [TASK-9932](../tasks/task-9932%20-%20Harden-Notes-module-review-findings.md) covers Honor explicit section selections in Notes Studio diagram generation. Existing completed correction is implemented at ec2b3e351e9772207ef09896dc28c3bafcd60fb6, outside the audited ancestry. It rejects any missing explicit section before the adapter is invoked; the pinned source still has the original fallback.
- [TASK-2422](../tasks/task-2422%20-%20Fix-Notes_Tasks-review-findings.md) covers Stop retrying unchanged checklist parse warnings ahead of stale notes. At the audited object this predicate still queues warning rows repeatedly. The completed fix at 1bfa98ee8b8227c69ce771d8ff4ff82a1fecb307 removed warning status as a reason to retry a current-version note in both count and list; verified outside audited ancestry.
- [TASK-9940](../tasks/task-9940%20-%20Harden-StudySuggestions-review-findings.md) covers Report a recovered study-suggestion anchor as ready after a successful retry, Make study-suggestion selection fingerprints unambiguous for manual topic lists. The pinned tree returns historical failures ahead of the active snapshot. Completed TASK-9940 implemented comparisons of job activity vs snapshot timestamps at 7d3c540c1f028917d17146ebda98704d03b43440, refined at 39d91afb43; both are outside the audited ancestry. Completed TASK-9940 implemented canonical structured JSON and a versioned SHA-256 digest with legacy lookup at 7d3c540c1f028917d17146ebda98704d03b43440 and 39d91afb43 outside the audited ancestry. The audited object still uses comma concatenation.

Prior records cited in newly verified findings are listed here for follow-up. The new task gives the pinned residual behavior, the earlier work’s scope and its own regression criteria.

- TASK-70 is cited by TASK-15721.2625.
- TASK-96 is cited by TASK-15721.2079, TASK-15721.2080, TASK-15721.2333.
- TASK-126 is cited by TASK-15721.3226, TASK-15721.3227.
- TASK-128 is cited by TASK-15721.3590.
- TASK-196 is cited by TASK-15721.1404.
- TASK-204 is cited by TASK-15721.1404, TASK-15721.1406.
- TASK-208 is cited by TASK-15721.3228.
- TASK-213 is cited by TASK-15721.1079, TASK-15721.1090, TASK-15721.1095.
- TASK-233 is cited by TASK-15721.1129.
- TASK-235 is cited by TASK-15721.2.
- TASK-246 is cited by TASK-15721.1276.
- TASK-249 is cited by TASK-15721.1.
- TASK-255 is cited by TASK-15721.1.
- TASK-263 is cited by TASK-15721.3374.
- TASK-264 is cited by TASK-15721.3375, TASK-15721.3376.
- TASK-269 is cited by TASK-15721.3373.
- TASK-277 is cited by TASK-15721.3374, TASK-15721.3378.
- TASK-329 is cited by TASK-15721.3147.
- TASK-331 is cited by TASK-15721.3217.
- TASK-340 is cited by TASK-15721.3349.
- TASK-351 is cited by TASK-15721.1422.
- TASK-356 is cited by TASK-15721.3343.
- TASK-378 is cited by TASK-15721.1504.
- TASK-379 is cited by TASK-15721.3312.
- TASK-381 is cited by TASK-15721.4023.
- TASK-383 is cited by TASK-15721.3312, TASK-15721.4026.
- TASK-384 is cited by TASK-15721.3254.
- TASK-389 is cited by TASK-15721.3059, TASK-15721.3060, TASK-15721.3061, TASK-15721.3062, TASK-15721.3063, TASK-15721.3067, TASK-15721.3068, TASK-15721.3070.
- TASK-397 is cited by TASK-15721.3537.
- TASK-418 is cited by TASK-15721.2098.
- TASK-434 is cited by TASK-15721.1698.
- TASK-458 is cited by TASK-15721.3350, TASK-15721.3351.
- TASK-474 is cited by TASK-15721.4109.
- TASK-490 is cited by TASK-15721.1408, TASK-15721.1415, TASK-15721.1416, TASK-15721.1417, TASK-15721.1419.
- TASK-490.8 is cited by TASK-15721.3054, TASK-15721.3124.
- TASK-503 is cited by TASK-15721.1148.
- TASK-504 is cited by TASK-15721.1170, TASK-15721.1173, TASK-15721.1174.
- TASK-515 is cited by TASK-15721.3055.
- TASK-528 is cited by TASK-15721.3053.
- TASK-2243 is cited by TASK-15721.3023.
- TASK-2244 is cited by TASK-15721.3021.
- TASK-2245 is cited by TASK-15721.3022.
- TASK-2257 is cited by TASK-15721.3086.
- TASK-2258 is cited by TASK-15721.13024.
- TASK-2279 is cited by TASK-15721.2021.
- TASK-2317 is cited by TASK-15721.3035.
- TASK-2334 is cited by TASK-15721.3361.
- TASK-2387 is cited by TASK-15721.3071, TASK-15721.3078.
- TASK-2405 is cited by TASK-15721.3229, TASK-15721.3230, TASK-15721.3231.
- TASK-2409 is cited by TASK-15721.1649, TASK-15721.1676, TASK-15721.1678, TASK-15721.1679, TASK-15721.1680.
- TASK-2422 is cited by TASK-15721.3050.
- TASK-9923 is cited by TASK-15721.2114, TASK-15721.2115, TASK-15721.2116, TASK-15721.2117, TASK-15721.2118.
- TASK-12787 is cited by TASK-15721.1710, TASK-15721.1712, TASK-15721.1713, TASK-15721.1729.
- TASK-9932 is cited by TASK-15721.3039, TASK-15721.3042.
- TASK-9933 is cited by TASK-15721.1218, TASK-15721.1219, TASK-15721.1220, TASK-15721.1221.
- TASK-9934 is cited by TASK-15721.2379.
- TASK-9940 is cited by TASK-15721.3110.
- TASK-9999 is cited by TASK-15721.3458.
- TASK-10000 is cited by TASK-15721.1246, TASK-15721.1613, TASK-15721.1615, TASK-15721.1616, TASK-15721.1617, TASK-15721.2727.
- TASK-12791 is cited by TASK-15721.2278, TASK-15721.2529, TASK-15721.2530.
- audit checkout record 10002 is cited by TASK-15721.1663, TASK-15721.1750.
- TASK-10003 is cited by TASK-15721.3012, TASK-15721.3013.
- TASK-10005 is cited by TASK-15721.1016, TASK-15721.1018, TASK-15721.1019, TASK-15721.1087.
- TASK-10006 is cited by TASK-15721.2579, TASK-15721.2584, TASK-15721.2585.
- TASK-12001 is cited by TASK-15721.1736.
- TASK-12008 is cited by TASK-15721.1648.
- TASK-12009 is cited by TASK-15721.2035.
- [audit record 12016](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12016%20-%20Implement-UserProfiles-contract-first-refactor.md) is cited by TASK-15721.1663, TASK-15721.1751.
- TASK-12021 is cited by TASK-15721.1218, TASK-15721.1219, TASK-15721.1648.
- [audit record 12022](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12022%20-%20Harden-Web-Scraping-review-findings-and-governed-preflight-analyzers.md) is cited by TASK-15721.2657, TASK-15721.2658, TASK-15721.2663, TASK-15721.2706.

## Leads, limits and resume point

- **Resolve billing subscriptions by Stripe customer in one acquired connection.** The nested checkout is real on customer webhook paths, but no shipped OSS caller invokes SubscriptionService.handle_webhook_event; first-party Stripe schema was retired in AuthNZ migrations 030–034. Ordinary enforcement calls other service methods. Confirm whether the optional external billing integration still invokes these hooks on a one-slot pool before filing.
- Full implementation coverage reconciles to the manifest across all 14 feature groups.
- All actionable findings have verified Backlog IDs. The lead above records the check needed to establish reachability.

Tests, fixtures, examples, non-runtime documentation, browser/third-party assets and model weights are contextual evidence, as specified in the manifest. Static matches did not earn implementation credit. SQLite traces and focused local tests are identified in their associated tasks. PostgreSQL findings rely on source and contract checks unless the task states that a live database run occurred.


## Batch handoff index

The review streams overlapped. This table gives a reproducible order for replaying the exact file ranges recorded above. The next file is the first uncovered manifest entry after accumulating each row in this order. The snapshot table records observed checkpoints. The finding column includes cross-module findings a batch joined to another task. Child numbers use the prefix TASK-15721.

| Review batch | New files in replay | Finding records | Next uncovered source in replay |
|---|---:|---|---|
| Package declarations | 89 | Declaration or forwarding review | 1 · `Dockerfiles/ACP/Dockerfile` |
| Import-only modules | 113 | Declaration or forwarding review | 1 · `Dockerfiles/ACP/Dockerfile` |
| Router and shared utilities | 38 | [TASK-15721.1](../tasks/task-15721.1%20-%20Page-VN-generation-history-in-the-database-before-decoding-revisions.md) and child suffixes 2–11 | 1 · `Dockerfiles/ACP/Dockerfile` |
| Jobs and storage | 1025 | [TASK-15721.8](../tasks/task-15721.8%20-%20Release-inactive-keys-from-process-local-API-rate-limiters.md) and child suffixes 1001–1022, 1024, 1026, 1028–1032, 1034–1374, 1376–1444, 1446–1546, 1548–1658, 1660–1666, 1668–1784, 1786–1829, 2419, 3024, 3027, 3029, 3031, 3191, 4001–4010, 4020–4026 | 20 · `Helper_Scripts/TTS_Installers/install_tts_omnivoice_sidecar.py` |
| Media and retrieval | 1111 | [TASK-15721.1006](../tasks/task-15721.1006%20-%20Scope-Jobs-idempotency-to-its-owner-on-SQLite-and-PostgreSQL.md) and child suffixes 1020, 1029, 1075, 1123, 1180, 1190, 1261, 1296, 1506, 1540, 1546, 1766, 1817, 1821–1824, 2001–2004, 2006, 2008–2022, 2024, 2026–2031, 2035–2233, 2235–2248, 2250–2355, 2358–2365, 2367–2462, 2464–2559, 2561–2581, 2583–2607, 2609–2687, 2689–2756, 2758–2833, 2835–2843, 2845–2854, 2856–2886, 2888–2905, 2907–2918, 2920–2979, 3025, 3028, 3032, 3047, 3085, 3218, 3300, 3325, 3382, 4101–4131 · [TASK-12791](../tasks/task-12791%20-%20Fix-TTS-module-review-findings.md) | 111 · `tldw_Server_API/Config_Files/Prompts/audio.prompts.yaml` |
| Knowledge and chat | 463 | [TASK-15721.1309](../tasks/task-15721.1309%20-%20Replace-derived-companion-cards-atomically-and-preserve-stable-card-IDs.md) and child suffixes 2556, 3001–3014, 3017, 3019–3023, 3026, 3030, 3034–3040, 3042–3050, 3052–3099, 3101–3107, 3109–3113, 3115–3153, 3155–3296, 3298–3640, 13024, 13026–13032 · [TASK-10003](../tasks/task-10003%20-%20Harden-Flashcards-core-review-findings.md) · [TASK-2422](../tasks/task-2422%20-%20Fix-Notes_Tasks-review-findings.md) · [TASK-9932](../tasks/task-9932%20-%20Harden-Notes-module-review-findings.md) · [TASK-9940](../tasks/task-9940%20-%20Harden-StudySuggestions-review-findings.md) | Complete |

The immutable commit and exclusions apply to each row. After the desktop connector returned write-lock timeouts, subsequent tasks were filed through the official Backlog CLI. The audit checked the issued IDs, parent, priority, acceptance criteria and saved records in the main checkout. No implementation file remains unreviewed.

Independent citation verification matched at least one reviewed production file and an in-range line or range in the pinned Git tree for every one of the 2,470 new task descriptions. Of those, 51 needed manual resolution of their citation format.


[Workload evidence, shared contracts, and outstanding checks](backend-api-audit-6fb5d1cb-shared-behavior.md) cover the additional hypotheses examined during the module reviews.

## Historical records

These records supplied context in the audit checkout. The linked versions preserve the titles and scope used during the review.

- Harden UserProfiles profile update review findings (audit record 10002). This record was present only in the original local Backlog.
- [Implement UserProfiles contract first refactor (audit record 12016)](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12016%20-%20Implement-UserProfiles-contract-first-refactor.md)
- [Move UserProfiles bulk flow into command service milestone (audit record 12016.8)](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12016.8%20-%20Move-UserProfiles-bulk-flow-into-command-service-milestone.md)
- [Verify UserProfiles profile version locking on Postgres (audit record 12016.9)](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12016.9%20-%20Verify-UserProfiles-profile-version-locking-on-Postgres.md)
- [Harden Web Scraping review findings and governed preflight analyzers (audit record 12022)](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12022%20-%20Harden-Web-Scraping-review-findings-and-governed-preflight-analyzers.md)
- [Design comprehensive repository audit with parallel agents (audit record 12023)](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12023%20-%20Design-comprehensive-repository-audit-with-parallel-agents.md)
- [Create comprehensive repository audit implementation plan (audit record 12024)](https://github.com/rmusser01/tldw_server/blob/6fb5d1cbf21f46f78d6bb77609f7bef3f47091b2/backlog/tasks/task-12024%20-%20Create-comprehensive-repository-audit-implementation-plan.md)
