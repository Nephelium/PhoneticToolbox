# 声道可视化模型的嵌入用法

生理参数合成（M10）的二维矢状面和三维模型可以单独挂进别的网页，或挂进带网页内核的桌面软件。入口是 `frontend/public/vocal-tract/embed.mjs`，可运行的最小例子在 [examples/m10-vocal-tract-view](../examples/m10-vocal-tract-view/index.html)。

视图只负责显示和拖拽。声道的形状由本项目的声道引擎按 VocalTractLab 的发音人和参数算出，以“状态”对象交给视图；视图不自己计算声道几何。

## 运行示例

在仓库根目录启动任意静态服务器，再打开示例页：

```powershell
python -m http.server 8080
# 浏览器打开 http://127.0.0.1:8080/docs/examples/m10-vocal-tract-view/
```

示例页左边是矢状面，右边是三维模型，数据是随示例保存的 /a/、/i/、/u/ 三帧状态。直接双击 HTML 文件不能运行，模块和数据必须经 HTTP 加载。

## 需要带走的文件

整份复制 `frontend/public/vocal-tract/` 最省事。只要视图时至少需要：

- `embed.mjs`、`embed.css`、`scene.js`、`geometry.mjs`、`anatomy.mjs`、`controls.mjs`、`face-model.mjs`、`head-model.mjs`、`jd2-jaw.mjs`、`stage-reference.mjs`、`rigid-contact.mjs`、`surface-contact.mjs`、`floor-contact.mjs`、`airway-mesh.mjs`、`model-pinch.mjs`、`i18n.mjs`、`theme.js`；
- `locales/`（界面文字）、`assets/head.json`、`assets/nasal.json`；
- `vendor/` 里的 `three.module.js`、`three.core.js`、`OrbitControls.js` 和 `THREE-LICENSE.txt`。只用矢状面时也要保留，因为模块在加载时引用它们。

直接使用底层类时再加上 `viewer.js`。

页面里用 import map 把 `three` 指到模块目录里的副本：

```html
<script type="importmap">{"imports":{"three":"./vocal-tract/vendor/three.module.js"}}</script>
```

## 最小用法

```html
<div id="tract" style="height:520px"></div>
<script type="module">
import {mountVocalTract} from './vocal-tract/embed.mjs';

const {metadata, states} = await (await fetch('./sample-JD2.json')).json();
const view = await mountVocalTract(document.getElementById('tract'), {
  metadata,              // 引擎的发音人元数据
  state: states.a,       // 引擎算好的一帧状态
  view: 'model',         // 'sagittal' 只画矢状面；'model' 带三维模型
});
view.update(states.i);   // 换一帧
</script>
```

容器必须有确定的高度。样式表 `embed.css` 由 `embed.mjs` 自己加载，不需要另外引用。

## 选项

| 选项 | 含义 |
| --- | --- |
| `metadata` | 必填。视图用到其中的 `parameters`（名称与上下限）、`speaker`、`lip_shape_limits`、`tongue_shape_limits`、`posterior_limits`。 |
| `state` | 首帧状态，可以稍后用 `update` 给。 |
| `view` | `'sagittal'`（默认）只建矢状面，不需要 WebGL；`'model'` 建三维模型，之后可用 `setView` 在两者间切换。二维发音人（`speaker` 以 `-2D` 结尾）只有矢状面。 |
| `pose` | `async pose => state`。给了它视图才可编辑，见下一节。不给时不显示控制点。 |
| `options` | 显示开关：`teeth`、`head`、`nose`、`labels`、`fullModel`（三维显示完整模型而非剖面）、`mode`（`'organs'`、`'airway'`、`'overlay'`）。牙齿默认显示。 |
| `theme` | `{dark, panel, ink, accent, muted, line}`。视图的中性色取自文档根元素的 `--panel`、`--ink`、`--green`、`--muted`、`--line`，深色调色板由 `<html data-theme="dark">` 打开；这个选项只是代为设置它们。宿主页面已有这些变量时不必传。 |
| `locale` | `'zh-CN'`、`'en'` 或 `'ja'`。 |
| `linkLips` | 拖下颌时是否带动唇开度，默认 `true`。 |
| `onChange(pose)`、`onSelect(organ)` | 发音姿态变化、选中器官变化时的回调。 |

## 返回的对象

| 成员 | 作用 |
| --- | --- |
| `update(state)` | 显示一帧状态，并把它作为之后拖拽的起点。 |
| `pose` | 当前发音姿态：`{params, tongue_shape, lip_shape, larynx_height, manual_root, lip_width}`。 |
| `setView('sagittal' \| 'model')` | 切换矢状面与三维模型。 |
| `setOptions(options)` | 修改显示开关。 |
| `select(organ)` | 选中 `'tongue'`、`'lips'` 或 `'velum'`。 |
| `resetView()` | 恢复默认机位和缩放。 |
| `undo()`、`redo()` | 撤销、重做一次拖拽。 |
| `setTheme(theme)` | 宿主换主题后调用，视图按新颜色重画。 |
| `destroy()` | 移除视图并释放 WebGL 资源。 |
| `viewer`、`element` | 底层的 `VocalTractViewer` 和它所在的元素，供需要更细控制时使用。 |

`snapshot(view)` 返回 `{metadata, state}` 的副本，可以存成 JSON，之后在没有引擎的页面里原样显示。示例数据就是这样得到的，只是把 `metadata` 裁到上表列出的字段、数值保留四位小数。

## 可编辑：接上引擎

状态来自引擎的 `pose` 操作：请求体是发音姿态（`params`、`manual_root`、`larynx_height`、`tongue_shape`、`lip_shape`、`lip_width`，以及截面数等计算选项），返回值就是视图要的状态。应用内的调用在 `frontend/public/vocal-tract/app.js` 的 `queuePose`，桌面版、网页版本机计算和服务器会话走的是同一个操作。

```js
const view = await mountVocalTract(host, {
  metadata, state, view: 'model',
  pose: async pose => engine.pose({...pose, section_count: 65}),   // 返回新状态
  onChange: pose => console.log(pose.params),
});
```

给了 `pose` 之后：

- 拖控制点，或直接按住舌、唇、软腭的本体拖动，视图把位移换成参数（始终在 `metadata.parameters` 的上下限内），向 `pose` 要新状态并显示。请求按顺序应答，拖动途中只保留最新的一次。
- 舌头联动：拖舌尖时舌叶和舌体按比例跟随，拖舌体时舌尖和舌叶跟随。按住 Alt 拖动只移动这一个控制点。
- 一次“按下、拖动、松开”是一步，Ctrl+Z 撤销，Ctrl+Y 或 Ctrl+Shift+Z 重做（焦点在视图内时生效），也可以调用 `undo()`、`redo()`。
- 三维视图里按住器官以外的地方拖动是旋转，滚轮缩放；按住 Shift 点器官只选中不拖动。

## 直接使用 VocalTractViewer

`embed.mjs` 只是薄封装。需要自己管理请求和撤销时可以直接用 `viewer.js` 导出的类，应用本身就是这样用的：

```js
import {VocalTractViewer} from './vocal-tract/viewer.js';
const viewer = new VocalTractViewer(host, (name, dx, dy, baseline, gesture) => {/* 拖拽 */},
  {onStart, onEnd, onSelect, sagittalOnly: false, editable: true});
viewer.metadata = metadata;
await viewer.load();
viewer.setView(false);        // true 为矢状面
viewer.update(state);
```

这时容器要自己提供样式（定位、尺寸，以及 `embed.css` 里的那些规则），并注意 `viewer.dispose()` 会把传入的容器元素一并移除。拖拽回调里可以用 `controls.mjs` 的 `moveControl(metadata, baseline, name, dx, dy, options)` 得到新参数。

## 放进桌面软件

视图是普通的网页模块，放进 Qt WebEngine、WebView2、Electron 等网页内核即可，用法与网页相同。三维模型需要 WebGL；只要矢状面时用 `view: 'sagittal'`，不依赖显卡。

## 来源与许可

- 状态里的声道几何来自 VocalTractLab 2.4 的发音人，按 GPL-3.0-or-later 使用，见 `resources/vocal_tract/THIRD_PARTY_NOTICES.md`。把状态数据连同视图再分发时要遵守同一许可。
- 头部外形 `assets/head.json`、鼻腔 `assets/nasal.json` 和 three 的来源与许可登记在 `third_party/source-registry.json`，three 的许可全文在 `vendor/THREE-LICENSE.txt`。
- 头、颈、面部皮肤和鼻腔只是显示用的参考，不参与面积函数和合成。
