(function() {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim() || '#00e5a0';
  var accent2 = style.getPropertyValue('--accent2').trim() || '#5b9eff';
  var accent3 = style.getPropertyValue('--accent3').trim() || '#ff7eb6';
  var ink = style.getPropertyValue('--ink').trim() || '#dde1ec';
  var muted = style.getPropertyValue('--muted').trim() || '#7a8094';
  var rule = style.getPropertyValue('--rule').trim() || '#2a3140';
  var bg2 = style.getPropertyValue('--bg2').trim() || '#141a24';
  var bg3 = style.getPropertyValue('--bg3').trim() || '#1e2632';
  var green = '#4ade80';
  var orange = '#fbbf24';
  var red = '#f87171';

  // ---- Chart 1: Telemetry Packet Field Distribution ----
  var chartTelemetry = echarts.init(document.getElementById('chart-telemetry'));
  chartTelemetry.setOption({
    backgroundColor: 'transparent',
    title: { text: '遥测包关键字段分布 (323/324 Bytes)', left: 'center', textStyle: { color: ink, fontSize: 15 } },
    tooltip: {
      trigger: 'item',
      backgroundColor: bg2, borderColor: rule, textStyle: { color: ink },
      formatter: function(p) {
        return p.name + '<br/>偏移: ' + p.value[0] + '-' + (p.value[0] + p.value[1] - 1) + ' 字节<br/>大小: ' + p.value[1] + ' B';
      }
    },
    legend: { data: ['运动状态', '车辆状态', '滑移率', '航点数据', '填充/保留'], textStyle: { color: muted }, top: 5, type: 'scroll' },
    grid: { left: '6%', right: '6%', bottom: '12%', top: 70 },
    xAxis: {
      type: 'value', name: '字节偏移', min: 0, max: 324,
      nameTextStyle: { color: muted },
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule, opacity: 0.2 } }
    },
    yAxis: {
      type: 'value', name: '大小 (B)', min: 0, max: 20,
      nameTextStyle: { color: muted },
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule, opacity: 0.2 } }
    },
    series: [
      {
        name: '运动状态', type: 'bar', stack: 'tel', barWidth: '60%',
        data: [[0, 12]],
        itemStyle: { color: accent },
        label: { show: true, formatter: 'Speed\n(0-11)', color: ink, fontSize: 10, position: 'top' }
      },
      {
        name: '车辆状态', type: 'bar', stack: 'tel',
        data: [[12, 16]],
        itemStyle: { color: accent2 },
        label: { show: true, formatter: 'Pos/Yaw\n(12-27)', color: ink, fontSize: 10, position: 'top' }
      },
      {
        name: '滑移率', type: 'bar', stack: 'tel',
        data: [[196, 16]],
        itemStyle: { color: accent3 },
        label: { show: true, formatter: 'TireSlip\n(196-211)', color: ink, fontSize: 10, position: 'top' }
      },
      {
        name: '航点数据', type: 'bar', stack: 'tel',
        data: [[220, 84]],
        itemStyle: { color: orange },
        label: { show: true, formatter: 'Waypoints\n(220-303)', color: ink, fontSize: 10, position: 'top' }
      },
      {
        name: '填充/保留', type: 'bar', stack: 'tel',
        data: [[304, 20]],
        itemStyle: { color: muted },
        label: { show: true, formatter: 'NormLine\n+Padding', color: ink, fontSize: 10, position: 'top' }
      }
    ]
  });

  // ---- Chart 2: Pipeline Latency Distribution ----
  var chartPipeline = echarts.init(document.getElementById('chart-pipeline'));
  chartPipeline.setOption({
    backgroundColor: 'transparent',
    title: { text: '安全管道各阶段延迟 (ms)', left: 'center', textStyle: { color: ink, fontSize: 15 } },
    tooltip: { trigger: 'axis', backgroundColor: bg2, borderColor: rule, textStyle: { color: ink } },
    legend: { data: ['延迟', '占比'], textStyle: { color: muted }, top: 5 },
    grid: { left: '10%', right: '10%', bottom: '10%', top: 60 },
    xAxis: {
      type: 'category',
      data: ['扩散优化\n(2步)', '安全检查', '卡尔曼滤波', '变化率限制', '简化MPC', '总计'],
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: ink, fontSize: 11, interval: 0 }
    },
    yAxis: [
      {
        type: 'value', name: '延迟 (ms)', nameTextStyle: { color: muted },
        axisLabel: { color: muted }, splitLine: { lineStyle: { color: rule, opacity: 0.3 } }
      },
      {
        type: 'value', name: '占比 (%)', nameTextStyle: { color: muted },
        axisLabel: { color: muted, formatter: '{value}%' }, splitLine: { show: false }
      }
    ],
    series: [
      {
        name: '延迟', type: 'bar', barWidth: '40%',
        data: [2.5, 0.5, 0.3, 0.2, 0.5, 4.0],
        itemStyle: {
          color: function(params) {
            var colors = [accent3, accent, accent2, accent2, orange, green];
            return colors[params.dataIndex];
          },
          borderRadius: [4, 4, 0, 0]
        },
        label: { show: true, position: 'top', color: ink, formatter: '{c} ms' }
      },
      {
        name: '占比', type: 'line', yAxisIndex: 1,
        data: [62.5, 12.5, 7.5, 5.0, 12.5, 100],
        lineStyle: { color: accent, width: 2, type: 'dashed' },
        itemStyle: { color: accent },
        symbol: 'circle', symbolSize: 8,
        label: { show: true, color: accent, formatter: '{c}%' }
      }
    ]
  });

  // ---- Chart 3: End-to-End Latency Breakdown ----
  var chartLatency = echarts.init(document.getElementById('chart-latency'));
  chartLatency.setOption({
    backgroundColor: 'transparent',
    title: { text: '30Hz 控制循环延迟分解 (总计 ~22ms)', left: 'center', textStyle: { color: ink, fontSize: 15 } },
    tooltip: {
      trigger: 'item',
      backgroundColor: bg2, borderColor: rule, textStyle: { color: ink },
      formatter: function(p) {
        return p.name + ': ' + p.value + ' ms (' + p.percent + '%)';
      }
    },
    legend: { orient: 'vertical', left: 'left', textStyle: { color: muted }, top: 'middle' },
    series: [{
      type: 'pie',
      radius: ['35%', '65%'],
      center: ['60%', '50%'],
      avoidLabelOverlap: true,
      itemStyle: { borderColor: bg2, borderWidth: 2 },
      label: {
        color: ink, fontSize: 12,
        formatter: function(p) { return p.name + '\n' + p.value + 'ms'; }
      },
      labelLine: { lineStyle: { color: rule } },
      emphasis: {
        itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0,229,160,0.3)' },
        label: { fontSize: 14, fontWeight: 'bold' }
      },
      data: [
        { value: 3, name: '画面捕获', itemStyle: { color: accent2 } },
        { value: 2, name: '图像预处理', itemStyle: { color: '#7ec8ff' } },
        { value: 8, name: '模型推理', itemStyle: { color: accent } },
        { value: 3, name: '扩散优化', itemStyle: { color: accent3 } },
        { value: 1, name: '安全检查', itemStyle: { color: orange } },
        { value: 1, name: '轨迹平滑', itemStyle: { color: '#ffafcc' } },
        { value: 1, name: '手柄输出', itemStyle: { color: '#a8dadc' } },
        { value: 1, name: '遥测接收', itemStyle: { color: muted } },
      ]
    }]
  });

  window.addEventListener('resize', function() {
    chartTelemetry.resize();
    chartPipeline.resize();
    chartLatency.resize();
  });
})();
