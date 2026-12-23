# Roxy Live2D PSD — Инструкция для Live2D Cubism и VTube Studio

## Что уже собрано
- [`Roxy_Live2D.psd`](./Roxy_Live2D.psd) (`864×1152`, 8-bit RGBA, совместим с бесплатной версией Live2D Cubism, т.к. помещается на один атлас `2048×2048`).
- Папка [`layers/`](./layers) — отдельные PNG каждого слоя для ручной проверки или правки.
- [`roxy.vtube.json`](./roxy.vtube.json) — шаблон конфига параметров для VTube Studio.

## Структура слоёв в PSD (сверху вниз)
- **Expressions** *(скрыты по умолчанию)*: `Eyes_Happy`, `Eye_R_Wink`, `Mouth_Happy`, `Mouth_Cat`, `Mouth_Sleepy`, `Mouth_Surprised`
- **Halo**: `Crown_Halo`
- **Head**:
  - `Bangs_Front`
  - **Brows**: `Brow_L`, `Brow_R`
  - **Eyes**: `Eyelash_Upper_L/R`, `Eyelash_Lower_L/R`, `Iris_L/R`, `Sclera_L/R`
  - `Blush` *(скрыт по умолчанию)*, `Mouth_Neutral`, `Side_Lock_L`, `Side_Lock_R`, `Head_Base`
- **Body**: `Toast_Bag`, `Baguette_Holster`, `Torso`, `Skirt`, `Arm_L`, `Arm_R`, `Legs`
- **Back_Hair**: `Pigtail_L`, `Pigtail_R`

## Быстрый старт в Live2D Cubism Editor
1. Перетащите `Roxy_Live2D.psd` в окно **Live2D Cubism Editor** (можно использовать бесплатную Free-версию).
2. **Обтравка глаз (Clipping ID):**
   - Скопируйте ID белка `Sclera_L` и вставьте в поле **Clipping ID** у `Iris_L`.
   - То же самое сделайте для `Iris_R` -> `Sclera_R`.
3. **Авто-меши (Auto-generate Mesh):**
   - Выделите все ArtMesh и нажмите `Ctrl+Shift+M` -> выберите **Standard** (для глаз/рта — **Heavy**).
4. **Базовый риг (Parameters):**
   - `ParamAngleX / Y / Z`: оберните папку `Head` + `Halo` + `Back_Hair` в Warp Deformer головы.
   - `ParamEyeBallX / Y`: двигайте `Iris_L` и `Iris_R` (благодаря Clipping ID они не выйдут за пределы `Sclera`).
   - `ParamEyeLOpen / ROpen`: опускайте `Eyelash_Upper_L/R` и сжимайте `Sclera_L/R` к линии нижних ресниц при `0.0`.
   - `ParamMouthOpenY / ParamMouthForm`: деформируйте `Mouth_Neutral` или привяжите прозрачность слоёв `Mouth_Happy` / `Mouth_Cat` / `Mouth_Surprised`.
   - **Физика (Physics):** добавьте маятники на `Pigtail_L`, `Pigtail_R`, `Side_Lock_L`, `Side_Lock_R`, `Toast_Bag`, `Baguette_Holster`, `Skirt` и `Crown_Halo`.
5. **Экспорт в VTube Studio:**
   - `File -> Export For Runtime -> Export as moc3 file` (поставьте галочку **Create Texture Atlas**, размер `2048×2048`).
   - Скопируйте папку с `.moc3`, `Roxy.model3.json`, `textures/` и положите рядом `roxy.vtube.json` (при необходимости переименуйте под имя вашей модели).
   - Поместите папку в `Steam/steamapps/common/VTube Studio/VTube Studio_Data/StreamingAssets/Live2DModels/`.
