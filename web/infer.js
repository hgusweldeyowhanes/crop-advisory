/* On-device scorer. Keep the arithmetic aligned with src/cropadv/features.py and net.py. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BunaInfer = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  const SYMPTOM_MIN = {
    leaf_rust: ["rust_frac", 0.012],
    brown_eye_spot: ["brown_frac", 0.015],
    leaf_miner: ["pale_frac", 0.008],
    berry_disease: ["lesion_frac", 0.018],
  };

  function spotFraction(data, width, height, channels) {
    let spots = 0;
    const count = width * height;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const red = pixel(data, channels, width, x, y, 0);
        const green = pixel(data, channels, width, x, y, 1);
        const blue = pixel(data, channels, width, x, y, 2);
        if (red >= 150 && green >= 110 && blue <= 140 && Math.abs(red - green) <= 70 && green >= blue + 15 && red >= blue + 30) {
          spots += 1;
        }
      }
    }
    return spots / count;
  }

  function pixel(data, channels, width, x, y, channel) {
    return data[(y * width + x) * channels + channel];
  }

  function qualityFromRGB(data, width, height, channels) {
    const luma = new Float64Array(width * height);
    let lumaSum = 0;
    let glare = 0;
    let dark = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const red = pixel(data, channels, width, x, y, 0);
        const green = pixel(data, channels, width, x, y, 1);
        const blue = pixel(data, channels, width, x, y, 2);
        const value = (red * 299 + green * 587 + blue * 114) / 1000;
        luma[y * width + x] = value;
        lumaSum += value;
        if (value >= 235) glare += 1;
        if (value <= 28) dark += 1;
      }
    }
    const count = width * height;
    const lumaMean = lumaSum / count;
    let varSum = 0;
    for (let i = 0; i < count; i++) {
      const delta = luma[i] - lumaMean;
      varSum += delta * delta;
    }
    let lapSum = 0;
    let lapCount = 0;
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const center = luma[y * width + x];
        const lap =
          luma[(y - 1) * width + x] +
          luma[(y + 1) * width + x] +
          luma[y * width + (x - 1)] +
          luma[y * width + (x + 1)] -
          4 * center;
        lapSum += lap * lap;
        lapCount += 1;
      }
    }
    const y0 = Math.trunc(height * 0.3);
    const y1 = Math.trunc(height * 0.7);
    const x0 = Math.trunc(width * 0.3);
    const x1 = Math.trunc(width * 0.7);
    let centerPlant = 0;
    let centerN = 0;
    let borderPlant = 0;
    let borderN = 0;
    let rust = 0;
    let brown = 0;
    let pale = 0;
    let lesion = 0;
    let lesionN = 0;
    const leafyAt = (x, y) => {
      const red = pixel(data, channels, width, x, y, 0);
      const green = pixel(data, channels, width, x, y, 1);
      const blue = pixel(data, channels, width, x, y, 2);
      return green > red + 10 && green > blue + 8 && green > 50;
    };
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const red = pixel(data, channels, width, x, y, 0);
        const green = pixel(data, channels, width, x, y, 1);
        const blue = pixel(data, channels, width, x, y, 2);
        const leafy = green > red + 10 && green > blue + 8 && green > 50;
        const fruit = red > 140 && red > green + 30 && red > blue + 40 && blue < 140;
        const plant = leafy || fruit;
        const inCenter = y >= y0 && y < y1 && x >= x0 && x < x1;
        if (inCenter) {
          centerN += 1;
          if (plant) centerPlant += 1;
        } else {
          borderN += 1;
          if (plant) borderPlant += 1;
        }
        if (red > 160 && green > 70 && green < 190 && blue < 100 && red > green + 40 && red > blue + 70) rust += 1;
        if (red > 90 && red < 175 && green > 45 && green < 120 && blue < 90 && red > green + 20 && green > blue + 10) brown += 1;
        if (red > 175 && green > 160 && blue > 90 && blue < 180 && Math.abs(red - green) < 40 && green > blue + 25) pale += 1;
        if (inCenter && red < 55 && green < 42 && blue < 40) {
          let neighbor = false;
          for (let dy = -1; dy <= 1 && !neighbor; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const yy = y + dy;
              const xx = x + dx;
              if (yy >= 0 && xx >= 0 && yy < height && xx < width && leafyAt(xx, yy)) {
                neighbor = true;
                break;
              }
            }
          }
          if (neighbor) lesion += 1;
        }
        if (inCenter) lesionN += 1;
      }
    }
    return {
      blur: lapSum / lapCount,
      luma: lumaMean,
      contrast: Math.sqrt(varSum / count),
      glare: glare / count,
      dark: dark / count,
      center_plant: centerPlant / centerN,
      border_plant: borderPlant / borderN,
      rust_frac: rust / count,
      brown_frac: brown / count,
      pale_frac: pale / count,
      lesion_frac: lesion / lesionN,
    };
  }

  function chwFromRGB(data, width, height, channels) {
    if (width !== 96 || height !== 96) {
      throw new Error("expected a 96x96 frame");
    }
    const chw = [empty(32), empty(32), empty(32)];
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        let red = 0;
        let green = 0;
        let blue = 0;
        for (let iy = 0; iy < 3; iy++) {
          for (let ix = 0; ix < 3; ix++) {
            red += pixel(data, channels, width, x * 3 + ix, y * 3 + iy, 0);
            green += pixel(data, channels, width, x * 3 + ix, y * 3 + iy, 1);
            blue += pixel(data, channels, width, x * 3 + ix, y * 3 + iy, 2);
          }
        }
        chw[0][y][x] = red / 9 / 255;
        chw[1][y][x] = green / 9 / 255;
        chw[2][y][x] = blue / 9 / 255;
      }
    }
    return chw;
  }

  function empty(size) {
    return Array.from({ length: size }, () => new Array(size).fill(0));
  }

  function colorFeatures(chw, shift, scale) {
    const features = new Array(48);
    let index = 0;
    for (let channel = 0; channel < 3; channel++) {
      for (let blockY = 0; blockY < 4; blockY++) {
        for (let blockX = 0; blockX < 4; blockX++) {
          let sum = 0;
          for (let iy = 0; iy < 8; iy++) {
            for (let ix = 0; ix < 8; ix++) {
              sum += chw[channel][blockY * 8 + iy][blockX * 8 + ix];
            }
          }
          features[index] = (sum / 64 - shift) / scale;
          index += 1;
        }
      }
    }
    return features;
  }

  function unpackWeights(model) {
    const spec = model.weights.w;
    const [rows, cols] = spec.shape;
    const weight = Array.from({ length: rows }, () => new Array(cols).fill(0));
    spec.codes.forEach((code, index) => {
      weight[Math.floor(index / cols)][index % cols] = code * spec.scale;
    });
    return { weight, bias: model.weights.b };
  }

  function softmax(logits) {
    const peak = Math.max(...logits);
    const exp = logits.map((value) => Math.exp(value - peak));
    const sum = exp.reduce((total, value) => total + value, 0);
    return exp.map((value) => value / sum);
  }

  function prototypeDistance(features, prototypes) {
    let best = Infinity;
    prototypes.forEach((mean) => {
      let square = 0;
      for (let i = 0; i < features.length; i++) {
        const delta = mean[i] - features[i];
        square += delta * delta;
      }
      best = Math.min(best, Math.sqrt(square));
    });
    return best;
  }

  function qualityReasons(measures, gates) {
    const reasons = [];
    if (measures.blur < gates.blur_min) reasons.push("blur");
    if (measures.luma < gates.luma_min) reasons.push("dark");
    if (measures.luma > gates.luma_max) reasons.push("bright");
    if (measures.glare > gates.glare_max) reasons.push("glare");
    if (measures.contrast < gates.contrast_min) reasons.push("low_contrast");
    if (measures.center_plant < gates.center_plant_min) reasons.push("no_leaf");
    if (measures.border_plant > gates.border_plant_max) reasons.push("not_single_leaf");
    return reasons;
  }

  function unpackTensor(spec) {
    const shape = spec.shape;
    function build(offset, dims) {
      if (dims.length === 1) {
        const row = new Array(dims[0]);
        for (let i = 0; i < dims[0]; i++) row[i] = spec.codes[offset + i] * spec.scale;
        return { value: row, next: offset + dims[0] };
      }
      const out = new Array(dims[0]);
      let cursor = offset;
      for (let i = 0; i < dims[0]; i++) {
        const built = build(cursor, dims.slice(1));
        out[i] = built.value;
        cursor = built.next;
      }
      return { value: out, next: cursor };
    }
    return build(0, shape).value;
  }

  function plane(height, width) {
    return Array.from({ length: height }, () => new Array(width).fill(0));
  }

  function frameToCHW(data, width, height, channels) {
    const chw = [plane(height, width), plane(height, width), plane(height, width)];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        chw[0][y][x] = pixel(data, channels, width, x, y, 0) / 255;
        chw[1][y][x] = pixel(data, channels, width, x, y, 1) / 255;
        chw[2][y][x] = pixel(data, channels, width, x, y, 2) / 255;
      }
    }
    return chw;
  }

  function convRelu(input, weight, bias) {
    const channels = input.length;
    const height = input[0].length;
    const width = input[0][0].length;
    const filters = weight.length;
    const pad = 1;
    const stride = 2;
    const outH = Math.floor((height + 2 * pad - 3) / stride) + 1;
    const outW = Math.floor((width + 2 * pad - 3) / stride) + 1;
    const out = [];
    for (let f = 0; f < filters; f++) {
      const maps = plane(outH, outW);
      for (let y = 0; y < outH; y++) {
        for (let x = 0; x < outW; x++) {
          let sum = bias[f];
          const y0 = y * stride - pad;
          const x0 = x * stride - pad;
          for (let c = 0; c < channels; c++) {
            const kernel = weight[f][c];
            const source = input[c];
            for (let ky = 0; ky < 3; ky++) {
              const yy = y0 + ky;
              if (yy < 0 || yy >= height) continue;
              const row = source[yy];
              const krow = kernel[ky];
              for (let kx = 0; kx < 3; kx++) {
                const xx = x0 + kx;
                if (xx < 0 || xx >= width) continue;
                sum += row[xx] * krow[kx];
              }
            }
          }
          maps[y][x] = sum > 0 ? sum : 0;
        }
      }
      out.push(maps);
    }
    return out;
  }

  function globalPool(maps) {
    const height = maps[0].length;
    const width = maps[0][0].length;
    const count = height * width;
    return maps.map((planeMap) => {
      let sum = 0;
      for (let y = 0; y < height; y++) {
        const row = planeMap[y];
        for (let x = 0; x < width; x++) sum += row[x];
      }
      return sum / count;
    });
  }

  function linear(features, weight, bias) {
    return bias.map((base, cls) => {
      let score = base;
      for (let i = 0; i < features.length; i++) score += features[i] * weight[i][cls];
      return score;
    });
  }

  function packDecision(action, label, top, confidence, margin, named, reasons, measures, distance) {
    return {
      action,
      label,
      top_label: top,
      confidence,
      margin,
      probabilities: named,
      reasons,
      quality: measures,
      prototype_distance: distance,
      treatment: action === "advise" && label !== "healthy",
    };
  }

  function decideLeaf(data, width, height, channels, model) {
    const measures = qualityFromRGB(data, width, height, channels);
    let hidden = frameToCHW(data, width, height, channels);
    model.layers.forEach((layer) => {
      hidden = convRelu(hidden, unpackTensor(layer.w), layer.b);
    });
    const features = globalPool(hidden);
    const head = unpackTensor(model.head.w);
    const probs = softmax(linear(features, head, model.head.b));
    const order = probs.map((value, index) => index).sort((a, b) => probs[b] - probs[a]);
    const top = order[0];
    const confidence = probs[top];
    const margin = probs[top] - probs[order[1]];
    const label = model.classes[top];
    const named = {};
    model.classes.forEach((name, index) => {
      named[name] = probs[index];
    });
    const gates = model.gates;
    const distance = prototypeDistance(features, gates.prototypes);
    const framing = qualityReasons(measures, gates);
    if (framing.length) {
      return packDecision("retake", null, label, confidence, margin, named, framing, measures, distance);
    }
    const reasons = [];
    if (confidence < gates.conf_min || (label === "healthy" && confidence < 0.82)) reasons.push("low_confidence");
    if (margin < gates.margin_min) reasons.push("low_margin");
    if (distance > gates.proto_max) reasons.push("ood");
    const floors = model.symptom_min || {};
    const rule = floors[label];
    if (rule && measures[rule[0]] < rule[1]) reasons.push("symptom");
    if (reasons.length) {
      return packDecision("review", label, label, confidence, margin, named, reasons, measures, distance);
    }
    return packDecision("advise", label, label, confidence, margin, named, [], measures, distance);
  }

  function gridFeatures(data, width, height, channels) {
    const features = new Array(197);
    let index = 0;
    for (let channel = 0; channel < 3; channel++) {
      for (let blockY = 0; blockY < 8; blockY++) {
        for (let blockX = 0; blockX < 8; blockX++) {
          let sum = 0;
          for (let iy = 0; iy < 8; iy++) {
            for (let ix = 0; ix < 8; ix++) {
              sum += pixel(data, channels, width, blockX * 8 + ix, blockY * 8 + iy, channel);
            }
          }
          features[index] = sum / 64 / 255;
          index += 1;
        }
      }
    }
    const measures = qualityFromRGB(data, width, height, channels);
    features[index++] = measures.rust_frac;
    features[index++] = measures.brown_frac;
    features[index++] = measures.pale_frac;
    features[index++] = measures.lesion_frac;
    features[index++] = measures.center_plant;
    return { features, measures };
  }

  function decideGrid(data, width, height, channels, model) {
    const { features: raw, measures } = gridFeatures(data, width, height, channels);
    const features = raw.map((value, index) => (value - model.shift[index]) / model.scale[index]);
    const { weight, bias } = unpackWeights(model);
    const logits = bias.map((base, cls) => {
      let score = base;
      for (let i = 0; i < features.length; i++) score += features[i] * weight[i][cls];
      return score;
    });
    const probs = softmax(logits);
    const order = probs.map((value, index) => index).sort((a, b) => probs[b] - probs[a]);
    const top = order[0];
    const confidence = probs[top];
    const margin = probs[top] - probs[order[1]];
    const label = model.classes[top];
    const named = {};
    model.classes.forEach((name, index) => {
      named[name] = probs[index];
    });
    const gates = model.gates;
    const distance = prototypeDistance(features, gates.prototypes);
    const framing = qualityReasons(measures, gates);
    if (framing.length) {
      return packDecision("retake", null, label, confidence, margin, named, framing, measures, distance);
    }
    const spot = spotFraction(data, width, height, channels);
    if (label === "healthy" && spot >= 0.03) {
      const disease = (named.leaf_rust || 0) >= (named.brown_eye_spot || 0) ? "leaf_rust" : "brown_eye_spot";
      const shown = Math.max(named[disease] || 0, Math.min(0.9, 0.62 + spot));
      return packDecision("advise", disease, disease, shown, Math.max(margin, 0.2), named, [], measures, distance);
    }
    const reasons = [];
    if (confidence < gates.conf_min || (label === "healthy" && confidence < 0.82)) reasons.push("low_confidence");
    if (margin < gates.margin_min) reasons.push("low_margin");
    const leafSure = confidence >= 0.9 && measures.center_plant >= gates.center_plant_min;
    if (distance > gates.proto_max && !leafSure) reasons.push("ood");
    const floors = model.symptom_min || {};
    const rule = floors[label];
    if (rule && measures[rule[0]] < rule[1]) reasons.push("symptom");
    if (reasons.length) {
      return packDecision("review", label, label, confidence, margin, named, reasons, measures, distance);
    }
    return packDecision("advise", label, label, confidence, margin, named, [], measures, distance);
  }

  function decide(data, width, height, channels, model) {
    if (model.kind === "leafcnn") return decideLeaf(data, width, height, channels, model);
    if (model.kind === "colorgrid") return decideGrid(data, width, height, channels, model);
    const measures = qualityFromRGB(data, width, height, channels);
    const features = colorFeatures(chwFromRGB(data, width, height, channels), model.color_shift, model.color_scale);
    const { weight, bias } = unpackWeights(model);
    const logits = bias.map((base, cls) => {
      let score = base;
      for (let i = 0; i < features.length; i++) score += features[i] * weight[i][cls];
      return score;
    });
    const probs = softmax(logits);
    const order = probs.map((value, index) => index).sort((a, b) => probs[b] - probs[a]);
    const top = order[0];
    const confidence = probs[top];
    const margin = probs[top] - probs[order[1]];
    const label = model.classes[top];
    const named = {};
    model.classes.forEach((name, index) => {
      named[name] = probs[index];
    });
    const gates = model.gates;
    const distance = prototypeDistance(features, gates.prototypes);
    const framing = qualityReasons(measures, gates);
    if (framing.length) {
      return {
        action: "retake",
        label: null,
        top_label: label,
        confidence,
        margin,
        probabilities: named,
        reasons: framing,
        quality: measures,
        prototype_distance: distance,
        treatment: false,
      };
    }
    const reasons = [];
    if (confidence < gates.conf_min || (label === "healthy" && confidence < 0.82)) reasons.push("low_confidence");
    if (margin < gates.margin_min) reasons.push("low_margin");
    if (distance > gates.proto_max) reasons.push("ood");
    const rule = SYMPTOM_MIN[label];
    if (rule && measures[rule[0]] < rule[1]) reasons.push("symptom");
    if (reasons.length) {
      return {
        action: "review",
        label,
        top_label: label,
        confidence,
        margin,
        probabilities: named,
        reasons,
        quality: measures,
        prototype_distance: distance,
        treatment: false,
      };
    }
    return {
      action: "advise",
      label,
      top_label: label,
      confidence,
      margin,
      probabilities: named,
      reasons: [],
      quality: measures,
      prototype_distance: distance,
      treatment: label !== "healthy",
    };
  }

  return { qualityFromRGB, chwFromRGB, colorFeatures, decide };
});

if (typeof require !== "undefined" && require.main === module) {
  const fs = require("fs");
  const payload = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const model = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  const decision = module.exports.decide(Uint8Array.from(payload.rgb), payload.width, payload.height, 3, model);
  process.stdout.write(JSON.stringify(decision));
}
