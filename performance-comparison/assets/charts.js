(function() {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim() || '#00d4ff';
  var accent2 = style.getPropertyValue('--accent2').trim() || '#7c5cfc';
  var accent3 = style.getPropertyValue('--accent3').trim() || '#ff6b9d';
  var ink = style.getPropertyValue('--ink').trim() || '#e4e6ef';
  var muted = style.getPropertyValue('--muted').trim() || '#8b8fa3';
  var rule = style.getPropertyValue('--rule').trim() || '#2d3142';
  var bg2 = style.getPropertyValue('--bg2').trim() || '#1a1d28';
  var green = style.getPropertyValue('--green').trim() || '#4ade80';
  var orange = style.getPropertyValue('--orange').trim() || '#fbbf24';
  var red = style.getPropertyValue('--red').trim() || '#f87171';

  // 原版用冷灰蓝，V2 用青紫渐变系，便于区分
  var colorV1 = muted;          // 原版 DrivingNet v18.3
  var colorV2 = accent2;        // V2 DrivingNetV2
  var colorV2New = accent3;     // V2 新增组件高亮
  var colorAccent = accent;     // 强调色

  // ---- Chart 1: 参数量对比 (分组柱状) ----
  var chartParams = echarts.init(document.getElementById('chart-params'));
  chartParams.setOption({
    backgroundColor: 'transparent',
    title: {
      text: '参数量对比 · 原版 vs V2 (单位: M)',
      left: 'center',
      textStyle: { color: ink, fontSize: 15, fontWeight: 600 }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink },
      formatter: function(params) {
        var html = '<div style="font-weight:600;margin-bottom:4px">' + params[0].axisValue + '</div>';
        params.forEach(function(p) {
          var val = p.value > 0 ? p.value.toFixed(3) + ' M' : '—';
          html += '<div style="color:' + p.color + '">' + p.seriesName + ': ' + val + '</div>';
        });
        return html;
      }
    },
    legend: {
      data: ['原版 DrivingNet v18.3', 'V2 DrivingNetV2'],
      textStyle: { color: muted },
      top: 30
    },
    grid: { left: '6%', right: '6%', bottom: '10%', top: 90, containLabel: true },
    xAxis: {
      type: 'category',
      data: ['ResNet-18 骨干', 'FC1 + 输出头', 'CBAM 注意力', 'VLA FiLM', '扩散优化头'],
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: ink, fontSize: 12, interval: 0 }
    },
    yAxis: {
      type: 'value',
      name: '参数量 (M)',
      nameTextStyle: { color: muted },
      axisLabel: {
        color: muted,
        formatter: function(v) { return v.toFixed(1); }
      },
      splitLine: { lineStyle: { color: rule, opacity: 0.3 } }
    },
    series: [
      {
        name: '原版 DrivingNet v18.3',
        type: 'bar',
        barWidth: '28%',
        itemStyle: {
          color: colorV1,
          borderRadius: [4, 4, 0, 0]
        },
        data: [11.700, 1.700, 0, 0, 0],
        label: {
          show: true, position: 'top', color: muted, fontSize: 11,
          formatter: function(p) { return p.value > 0 ? p.value.toFixed(2) : ''; }
        }
      },
      {
        name: 'V2 DrivingNetV2',
        type: 'bar',
        barWidth: '28%',
        itemStyle: {
          color: function(params) {
            // CBAM / FiLM / 扩散头为新增组件，高亮显示
            if (params.dataIndex >= 2) return colorV2New;
            return colorV2;
          },
          borderRadius: [4, 4, 0, 0]
        },
        data: [11.700, 1.700, 0.028, 0.132, 0.500],
        label: {
          show: true, position: 'top', color: ink, fontSize: 11,
          formatter: function(p) { return p.value > 0 ? p.value.toFixed(3) : ''; }
        }
      }
    ]
  });
  // 叠加总计标注
  chartParams.setOption({
    graphic: [
      {
        type: 'text',
        right: '6%', top: 60,
        style: {
          text: '原版总计 13.40M  ·  V2 新增 0.66M  ·  V2 总计 14.06M',
          fill: colorAccent,
          fontSize: 12,
          fontWeight: 600
        }
      }
    ]
  });

  // ---- Chart 2: 延迟对比 (横向分组柱状) ----
  var chartLatency = echarts.init(document.getElementById('chart-latency'));
  var stages = ['画面捕获', '图像预处理', '模型推理', 'FiLM 调制', '扩散优化', '安全检查', '轨迹平滑', '手柄输出'];
  var v1Latency = [3, 2, 8, 0, 0, 0, 0, 1];
  var v2Latency = [3, 2, 8.3, 0.5, 3, 1, 1, 1];
  chartLatency.setOption({
    backgroundColor: 'transparent',
    title: {
      text: '推理延迟分解 · 各阶段耗时 (单位: ms)',
      left: 'center',
      textStyle: { color: ink, fontSize: 15, fontWeight: 600 }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink },
      formatter: function(params) {
        var html = '<div style="font-weight:600;margin-bottom:4px">' + params[0].axisValue + '</div>';
        params.forEach(function(p) {
          var val = p.value > 0 ? p.value + ' ms' : '—';
          html += '<div style="color:' + p.color + '">' + p.seriesName + ': ' + val + '</div>';
        });
        return html;
      }
    },
    legend: {
      data: ['原版 DrivingNet v18.3', 'V2 DrivingNetV2', '30Hz 周期阈值'],
      textStyle: { color: muted },
      top: 30
    },
    grid: { left: '4%', right: '8%', bottom: '6%', top: 90, containLabel: true },
    xAxis: {
      type: 'value',
      name: '耗时 (ms)',
      nameTextStyle: { color: muted },
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule, opacity: 0.3 } },
      max: 33
    },
    yAxis: {
      type: 'category',
      data: stages,
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: ink, fontSize: 12 }
    },
    series: [
      {
        name: '原版 DrivingNet v18.3',
        type: 'bar',
        barWidth: '26%',
        itemStyle: { color: colorV1, borderRadius: [0, 4, 4, 0] },
        data: v1Latency,
        label: {
          show: true, position: 'right', color: muted, fontSize: 11,
          formatter: function(p) { return p.value > 0 ? p.value + 'ms' : ''; }
        }
      },
      {
        name: 'V2 DrivingNetV2',
        type: 'bar',
        barWidth: '26%',
        itemStyle: {
          color: function(params) {
            // 新增阶段高亮
            var newIdx = [3, 4, 5, 6];
            if (newIdx.indexOf(params.dataIndex) >= 0) return colorV2New;
            return colorV2;
          },
          borderRadius: [0, 4, 4, 0]
        },
        data: v2Latency,
        label: {
          show: true, position: 'right', color: ink, fontSize: 11,
          formatter: function(p) { return p.value > 0 ? p.value + 'ms' : ''; }
        }
      }
    ]
  });
  // 标注 33ms 30Hz 周期阈值线 + 总计
  chartLatency.setOption({
    series: [
      {},
      {},
      {
        name: '30Hz 周期阈值',
        type: 'line',
        markLine: {
          symbol: 'none',
          lineStyle: { color: red, type: 'dashed', width: 1.5 },
          label: {
            formatter: '30Hz 周期上限 33ms',
            color: red,
            fontSize: 11,
            position: 'end'
          },
          data: [{ xAxis: 33 }]
        },
        data: []
      }
    ],
    graphic: [
      {
        type: 'text',
        right: '8%', top: 60,
        style: {
          text: '原版总计 ~14ms (余量 19ms)  ·  V2 总计 ~20ms (余量 13ms)',
          fill: colorAccent,
          fontSize: 12,
          fontWeight: 600
        }
      }
    ]
  });

  // ---- Chart 3: VRAM 占用对比 (分组柱状, 双单位) ----
  var chartVram = echarts.init(document.getElementById('chart-vram'));
  // 统一使用 MB 单位便于对比
  var vramItems = ['模型权重', 'CLIP 模型', '扩散头', '推理峰值', '训练峰值'];
  var v1Vram = [54, 0, 0, 2048, 6144];   // 推理峰值 ~2GB, 训练峰值 ~6GB
  var v2Vram = [56, 350, 500, 3072, 7168]; // 推理峰值 ~3GB, 训练峰值 ~7GB
  chartVram.setOption({
    backgroundColor: 'transparent',
    title: {
      text: 'VRAM 占用对比 · 原版 vs V2 (单位: MB)',
      left: 'center',
      textStyle: { color: ink, fontSize: 15, fontWeight: 600 }
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      backgroundColor: bg2,
      borderColor: rule,
      textStyle: { color: ink },
      formatter: function(params) {
        var html = '<div style="font-weight:600;margin-bottom:4px">' + params[0].axisValue + '</div>';
        params.forEach(function(p) {
          var val = p.value > 0
            ? (p.value >= 1024 ? (p.value / 1024).toFixed(2) + ' GB' : p.value + ' MB')
            : '—';
          html += '<div style="color:' + p.color + '">' + p.seriesName + ': ' + val + '</div>';
        });
        return html;
      }
    },
    legend: {
      data: ['原版 DrivingNet v18.3', 'V2 DrivingNetV2'],
      textStyle: { color: muted },
      top: 30
    },
    grid: { left: '6%', right: '6%', bottom: '10%', top: 90, containLabel: true },
    xAxis: {
      type: 'category',
      data: vramItems,
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: ink, fontSize: 12, interval: 0 }
    },
    yAxis: {
      type: 'value',
      name: '显存 (MB)',
      nameTextStyle: { color: muted },
      axisLabel: {
        color: muted,
        formatter: function(v) {
          return v >= 1024 ? (v / 1024).toFixed(0) + 'G' : v;
        }
      },
      splitLine: { lineStyle: { color: rule, opacity: 0.3 } }
    },
    series: [
      {
        name: '原版 DrivingNet v18.3',
        type: 'bar',
        barWidth: '28%',
        itemStyle: { color: colorV1, borderRadius: [4, 4, 0, 0] },
        data: v1Vram,
        label: {
          show: true, position: 'top', color: muted, fontSize: 11,
          formatter: function(p) {
            if (p.value <= 0) return '';
            return p.value >= 1024 ? (p.value / 1024).toFixed(1) + 'G' : p.value + 'M';
          }
        }
      },
      {
        name: 'V2 DrivingNetV2',
        type: 'bar',
        barWidth: '28%',
        itemStyle: {
          color: function(params) {
            // CLIP / 扩散头为新增显存占用
            if (params.dataIndex === 1 || params.dataIndex === 2) return colorV2New;
            return colorV2;
          },
          borderRadius: [4, 4, 0, 0]
        },
        data: v2Vram,
        label: {
          show: true, position: 'top', color: ink, fontSize: 11,
          formatter: function(p) {
            if (p.value <= 0) return '';
            return p.value >= 1024 ? (p.value / 1024).toFixed(1) + 'G' : p.value + 'M';
          }
        }
      }
    ]
  });
  chartVram.setOption({
    graphic: [
      {
        type: 'text',
        right: '6%', top: 60,
        style: {
          text: 'RTX 4060 8GB 完全满足  ·  V2 推理 ~3GB  ·  训练 ~7GB',
          fill: colorAccent,
          fontSize: 12,
          fontWeight: 600
        }
      }
    ]
  });

  // ---- Resize ----
  window.addEventListener('resize', function() {
    chartParams.resize();
    chartLatency.resize();
    chartVram.resize();
  });
})();
