// Exact counts of executed instructions by class, from CUPTI's SASS metrics (the code is patched, no hardware counters):
//   g++ -O2 -shared -fPIC -o sasscount.so sasscount.cpp -I$CUDA/include -I$CUDA/extras/CUPTI/include -L$CUDA/extras/CUPTI/lib64 -lcupti
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_sass_metrics.h>
#define OK(call) do { CUptiResult r = call; if (r != CUPTI_SUCCESS) { const char* e; cuptiGetResultString(r, &e); fprintf(stderr, "%s: %s\n", #call, e); return r; } } while (0)
static std::vector<CUpti_SassMetrics_Config> cfg;
extern "C" int sass_begin(CUcontext ctx, const char** names, int n) {
    CUpti_Profiler_Initialize_Params ip = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    OK(cuptiProfilerInitialize(&ip));
    CUpti_Device_GetChipName_Params cp = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    OK(cuptiDeviceGetChipName(&cp));
    cfg.assign(n, CUpti_SassMetrics_Config{});
    for (int i = 0; i < n; i++) {
        CUpti_SassMetrics_GetProperties_Params p = {CUpti_SassMetrics_GetProperties_Params_STRUCT_SIZE};
        p.pChipName = cp.pChipName; p.pMetricName = names[i];
        OK(cuptiSassMetricsGetProperties(&p));
        cfg[i].metricId = p.metric.metricId;
        cfg[i].outputGranularity = CUPTI_SASS_METRICS_OUTPUT_GRANULARITY_GPU;
    }
    CUpti_SassMetricsSetConfig_Params sp = {CUpti_SassMetricsSetConfig_Params_STRUCT_SIZE};
    sp.pConfigs = cfg.data(); sp.numOfMetricConfig = n; sp.deviceIndex = 0;
    OK(cuptiSassMetricsSetConfig(&sp));
    CUpti_SassMetricsEnable_Params ep = {CUpti_SassMetricsEnable_Params_STRUCT_SIZE};
    ep.enableLazyPatching = 1; ep.ctx = ctx;
    OK(cuptiSassMetricsEnable(&ep));
    return 0;
}
extern "C" int sass_end(CUcontext ctx, unsigned long long* total) {
    CUpti_SassMetricsGetDataProperties_Params gp = {CUpti_SassMetricsGetDataProperties_Params_STRUCT_SIZE};
    gp.ctx = ctx;
    OK(cuptiSassMetricsGetDataProperties(&gp));
    for (size_t i = 0; i < cfg.size(); i++) total[i] = 0;
    if (gp.numOfInstances && gp.numOfPatchedInstructionRecords) {
        std::vector<CUpti_SassMetrics_Data> d(gp.numOfPatchedInstructionRecords);
        std::vector<CUpti_SassMetrics_InstanceValue> v(d.size() * gp.numOfInstances * cfg.size());
        for (size_t r = 0; r < d.size(); r++) d[r].pInstanceValues = &v[r * gp.numOfInstances * cfg.size()];
        CUpti_SassMetricsFlushData_Params fp = {CUpti_SassMetricsFlushData_Params_STRUCT_SIZE};
        fp.ctx = ctx; fp.numOfInstances = gp.numOfInstances; fp.numOfPatchedInstructionRecords = d.size(); fp.pMetricsData = d.data();
        OK(cuptiSassMetricsFlushData(&fp));
        for (auto& x : v) for (size_t i = 0; i < cfg.size(); i++) if (x.value && x.metricId == cfg[i].metricId) total[i] += x.value;
        for (auto& x : d) free((void*)x.functionName);
    }
    CUpti_SassMetricsDisable_Params dp = {CUpti_SassMetricsDisable_Params_STRUCT_SIZE};
    dp.ctx = ctx;
    OK(cuptiSassMetricsDisable(&dp));
    CUpti_SassMetricsUnsetConfig_Params up = {CUpti_SassMetricsUnsetConfig_Params_STRUCT_SIZE};
    up.deviceIndex = 0;
    OK(cuptiSassMetricsUnsetConfig(&up));
    return 0;
}
