// SESSION: In-browser MediaRecorder capture component implementing Streamlit Component v1 protocol.
(function () {
  var START_TIMEOUT_MS = 8000;
  var SILENCE_THRESHOLD = 0.015;
  var SILENCE_ALERT_MS = 4000;

  var root = document.getElementById("root");
  var idlePlaceholder = document.getElementById("idlePlaceholder");
  var previewVideo = document.getElementById("previewVideo");
  var framingGuide = document.getElementById("framingGuide");
  var audioOnlyBadge = document.getElementById("audioOnlyBadge");
  var startingRow = document.getElementById("startingRow");
  var liveRow = document.getElementById("liveRow");
  var timerText = document.getElementById("timerText");
  var liveStatusText = document.getElementById("liveStatusText");
  var micFill = document.getElementById("micFill");
  var liveWarnText = document.getElementById("liveWarnText");
  var noticeBox = document.getElementById("noticeBox");
  var noticeDot = document.getElementById("noticeDot");
  var noticeText = document.getElementById("noticeText");
  var primaryBtn = document.getElementById("primaryBtn");
  var deviceDrawer = document.getElementById("deviceDrawer");
  var cameraSelect = document.getElementById("cameraSelect");
  var micSelect = document.getElementById("micSelect");

  var state = "idle"; // idle | starting | live | stopping | error
  var maxDurationS = 180;
  var lastResetNonce = null;
  var activeSessionId = null;

  var mediaStream = null;
  var previewStream = null;
  var recorder = null;
  var recordedChunks = [];
  var selectedMime = "";
  var audioOnly = false;
  var camNote = "";

  var startTimeoutTimer = null;
  var liveLoopHandle = null;
  var capTimeoutTimer = null;

  var recStarted = false;
  var videoPlaying = false;
  var recStartPerf = 0;
  var liveStartPerf = 0;
  var lastSoundPerf = 0;

  var audioCtx = null;
  var analyser = null;
  var timeData = null;
  var sourceNode = null;

  var seqCounter = 0;
  function makeUuid() {
    if (window.crypto && window.crypto.randomUUID) {
      return window.crypto.randomUUID();
    }
    seqCounter += 1;
    return "sess-" + Date.now() + "-" + seqCounter;
  }

  function postMsg(type, payload) {
    window.parent.postMessage(
      Object.assign({ isStreamlitMessage: true, type: type }, payload || {}),
      "*"
    );
  }

  function sendValue(val) {
    postMsg("streamlit:setComponentValue", { value: val, dataType: "json" });
  }

  function syncHeight() {
    var h = Math.ceil(root.getBoundingClientRect().height) + 4;
    postMsg("streamlit:setFrameHeight", { height: h });
  }

  function mapErrorMessage(part, errName, fallbackMsg) {
    var label = part === "camera" ? "Camera" : (part === "microphone" ? "Microphone" : "Device");
    if (errName === "NotAllowedError" || errName === "PermissionDeniedError") {
      return label + " permission denied. Click the camera icon in the address bar to allow access, then try again.";
    }
    if (errName === "NotFoundError" || errName === "DevicesNotFoundError") {
      return "No " + part + " device was found. Connect a " + part + " and try again.";
    }
    if (errName === "NotReadableError" || errName === "TrackStartError") {
      return label + " is in use by another app (such as Zoom, Google Meet, or Photo Booth). Close that app and try again.";
    }
    return fallbackMsg || (label + " error (" + (errName || "unknown") + ").");
  }

  function setNotice(msg, tone) {
    if (!msg) {
      noticeBox.classList.add("hidden");
      noticeText.textContent = "";
      syncHeight();
      return;
    }
    noticeDot.className = "dot " + (tone || "warn");
    noticeText.textContent = msg;
    noticeBox.classList.remove("hidden");
    syncHeight();
  }

  function formatTimer(sec) {
    var whole = Math.max(0, Math.floor(sec));
    var mm = String(Math.floor(whole / 60)).padStart(2, "0");
    var ss = String(whole % 60).padStart(2, "0");
    return mm + ":" + ss;
  }

  function renderUI() {
    idlePlaceholder.classList.add("hidden");
    previewVideo.classList.add("hidden");
    previewVideo.classList.remove("stealth");
    framingGuide.classList.add("hidden");
    audioOnlyBadge.classList.add("hidden");
    startingRow.classList.add("hidden");
    liveRow.classList.add("hidden");
    primaryBtn.disabled = false;

    if (state === "idle") {
      idlePlaceholder.textContent = "Camera off";
      idlePlaceholder.classList.remove("hidden");
      primaryBtn.textContent = "Start interview";
    } else if (state === "starting") {
      idlePlaceholder.textContent = "Starting camera";
      idlePlaceholder.classList.remove("hidden");
      previewVideo.classList.remove("hidden");
      previewVideo.classList.add("stealth");
      startingRow.classList.remove("hidden");
      primaryBtn.textContent = "Stop and analyze";
    } else if (state === "live") {
      if (audioOnly) {
        audioOnlyBadge.classList.remove("hidden");
      } else {
        previewVideo.classList.remove("hidden");
        framingGuide.classList.remove("hidden");
      }
      liveRow.classList.remove("hidden");
      primaryBtn.textContent = "Stop and analyze";
    } else if (state === "stopping") {
      idlePlaceholder.textContent = "Finalizing recording";
      idlePlaceholder.classList.remove("hidden");
      primaryBtn.textContent = "Stopping...";
      primaryBtn.disabled = true;
    } else if (state === "error") {
      idlePlaceholder.textContent = "Camera off";
      idlePlaceholder.classList.remove("hidden");
      primaryBtn.textContent = "Try again";
    }
    syncHeight();
  }

  function cleanupTimers() {
    if (startTimeoutTimer) {
      clearTimeout(startTimeoutTimer);
      startTimeoutTimer = null;
    }
    if (capTimeoutTimer) {
      clearTimeout(capTimeoutTimer);
      capTimeoutTimer = null;
    }
    if (liveLoopHandle) {
      clearInterval(liveLoopHandle);
      liveLoopHandle = null;
    }
  }

  function releaseMediaResources() {
    cleanupTimers();
    try {
      if (sourceNode) {
        sourceNode.disconnect();
        sourceNode = null;
      }
      if (audioCtx) {
        audioCtx.close().catch(function () {});
        audioCtx = null;
      }
    } catch (e) {}
    analyser = null;
    timeData = null;

    if (mediaStream) {
      mediaStream.getTracks().forEach(function (track) {
        try {
          track.stop();
        } catch (e) {}
      });
      mediaStream = null;
    }
    if (previewStream) {
      previewStream.getTracks().forEach(function (track) {
        try {
          track.stop();
        } catch (e) {}
      });
      previewStream = null;
    }
    try {
      previewVideo.pause();
    } catch (e) {}
    previewVideo.srcObject = null;
    previewVideo.removeAttribute("src");
  }

  async function refreshDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      var devs = await navigator.mediaDevices.enumerateDevices();
      var cams = devs.filter(function (d) { return d.kind === "videoinput" && d.label; });
      var mics = devs.filter(function (d) { return d.kind === "audioinput" && d.label; });
      if (cams.length === 0 && mics.length === 0) return;

      var prevCam = cameraSelect.value;
      var prevMic = micSelect.value;
      cameraSelect.innerHTML = "";
      micSelect.innerHTML = "";

      cams.forEach(function (d, idx) {
        var opt = document.createElement("option");
        opt.value = d.deviceId;
        opt.textContent = d.label || ("Camera " + (idx + 1));
        cameraSelect.appendChild(opt);
      });
      if (prevCam) cameraSelect.value = prevCam;

      mics.forEach(function (d, idx) {
        var opt = document.createElement("option");
        opt.value = d.deviceId;
        opt.textContent = d.label || ("Microphone " + (idx + 1));
        micSelect.appendChild(opt);
      });
      if (prevMic) micSelect.value = prevMic;

      deviceDrawer.classList.remove("hidden");
      syncHeight();
    } catch (e) {}
  }

  function pickMimeType(isAudioOnly) {
    if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) return "";
    var candidates = isAudioOnly
      ? ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "video/webm"]
      : ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm", "video/mp4"];
    for (var i = 0; i < candidates.length; i += 1) {
      if (MediaRecorder.isTypeSupported(candidates[i])) {
        return candidates[i];
      }
    }
    return "";
  }

  function setupAnalyser(audioTrack) {
    if (!audioTrack) return;
    var AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextCtor) return;
    try {
      audioCtx = new AudioContextCtor();
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(function () {});
      }
      var audOnlyStream = new MediaStream([audioTrack]);
      sourceNode = audioCtx.createMediaStreamSource(audOnlyStream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      timeData = new Float32Array(analyser.fftSize);
      sourceNode.connect(analyser);
    } catch (e) {
      analyser = null;
    }
  }

  function readMicLevel() {
    if (!analyser || !timeData) return 0;
    try {
      if (analyser.getFloatTimeDomainData) {
        analyser.getFloatTimeDomainData(timeData);
        var sum = 0;
        for (var i = 0; i < timeData.length; i += 1) {
          sum += timeData[i] * timeData[i];
        }
        return Math.sqrt(sum / timeData.length);
      }
      var bytes = new Uint8Array(analyser.fftSize);
      analyser.getByteTimeDomainData(bytes);
      var bsum = 0;
      for (var j = 0; j < bytes.length; j += 1) {
        var norm = (bytes[j] - 128) / 128.0;
        bsum += norm * norm;
      }
      return Math.sqrt(bsum / bytes.length);
    } catch (e) {
      return 0;
    }
  }

  function tryPromoteToLive() {
    if (state !== "starting") return;
    var audTracks = mediaStream ? mediaStream.getAudioTracks() : [];
    var audTrack = audTracks[0] || null;
    var audReady = Boolean(audTrack && audTrack.readyState === "live" && !audTrack.muted);
    var vidReady = audioOnly || videoPlaying;
    if (!recStarted || !vidReady || !audReady) return;

    if (startTimeoutTimer) {
      clearTimeout(startTimeoutTimer);
      startTimeoutTimer = null;
    }

    state = "live";
    liveStartPerf = performance.now();
    lastSoundPerf = liveStartPerf;
    timerText.textContent = "00:00";
    liveStatusText.textContent = audioOnly ? "Audio-only recording" : "Recording";
    liveWarnText.classList.add("hidden");
    renderUI();

    sendValue({
      id: activeSessionId,
      event: "live",
      audio_only: audioOnly,
      cam_note: camNote,
    });

    capTimeoutTimer = setTimeout(function () {
      if (state === "live") {
        setNotice("Reached " + maxDurationS + " s session limit. Recording stopped automatically.", "warn");
        stopInterview(false);
      }
    }, maxDurationS * 1000);

    liveLoopHandle = setInterval(function () {
      if (state !== "live") return;
      var now = performance.now();
      var elapsed = (now - liveStartPerf) / 1000.0;
      timerText.textContent = formatTimer(elapsed);

      var aTrack = mediaStream ? mediaStream.getAudioTracks()[0] : null;
      var vTrack = mediaStream ? mediaStream.getVideoTracks()[0] : null;
      var warns = [];

      if (!aTrack || aTrack.readyState !== "live") {
        warns.push("Microphone not connected");
        micFill.style.width = "0%";
      } else {
        var rms = readMicLevel();
        var pct = Math.min(100, Math.round(rms * 550));
        micFill.style.width = pct + "%";
        if (rms >= SILENCE_THRESHOLD) {
          lastSoundPerf = now;
        } else if (now - lastSoundPerf >= SILENCE_ALERT_MS) {
          warns.push("No sound from the microphone");
        }
      }

      if (!audioOnly && (!vTrack || vTrack.readyState !== "live")) {
        warns.push("Camera not connected");
        liveStatusText.textContent = "Camera not connected";
      } else {
        liveStatusText.textContent = audioOnly ? "Audio-only recording" : "Recording";
      }

      if (warns.length > 0) {
        liveWarnText.textContent = warns.join(" / ");
        liveWarnText.classList.remove("hidden");
      } else {
        liveWarnText.classList.add("hidden");
      }
      syncHeight();
    }, 100);
  }

  function failStarting(part, errName, message) {
    var failId = activeSessionId || makeUuid();
    releaseMediaResources();
    recorder = null;
    recordedChunks = [];
    state = "error";
    setNotice(message, "bad");
    renderUI();
    sendValue({
      id: failId,
      event: "error",
      part: part,
      name: errName || "Error",
      message: message,
    });
  }

  async function startInterview() {
    if (state === "starting" || state === "live" || state === "stopping") return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      failStarting("browser", "NotSupportedError", "Media capture is unavailable in this browser context.");
      return;
    }

    activeSessionId = makeUuid();
    recordedChunks = [];
    recStarted = false;
    videoPlaying = false;
    audioOnly = false;
    camNote = "";
    setNotice("", "");
    state = "starting";
    renderUI();

    var videoConstraints = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 24 },
      facingMode: "user",
    };
    if (cameraSelect.value) {
      videoConstraints.deviceId = { exact: cameraSelect.value };
    }
    var audioConstraints = {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    };
    if (micSelect.value) {
      audioConstraints.deviceId = { exact: micSelect.value };
    }

    startTimeoutTimer = setTimeout(function () {
      if (state !== "starting") return;
      var aTrack = mediaStream ? mediaStream.getAudioTracks()[0] : null;
      var failingPart = "recorder";
      if (!audioOnly && !videoPlaying) {
        failingPart = "camera";
      } else if (!aTrack || aTrack.readyState !== "live" || aTrack.muted) {
        failingPart = "microphone";
      }
      failStarting(
        failingPart,
        "TimeoutError",
        "Could not start the camera and microphone (" + failingPart + ")."
      );
    }, START_TIMEOUT_MS);

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: audioConstraints,
      });
    } catch (firstErr) {
      if (state !== "starting") {
        releaseMediaResources();
        return;
      }
      // Retry audio-only so missing/denied camera degrades cleanly when microphone works
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: false,
          audio: audioConstraints,
        });
        audioOnly = true;
        camNote = mapErrorMessage("camera", firstErr && firstErr.name, firstErr && firstErr.message);
        setNotice(camNote + " Continuing audio-only (Visual excluded: no camera).", "warn");
      } catch (micErr) {
        var msg = mapErrorMessage("microphone", micErr && micErr.name, micErr && micErr.message);
        failStarting("microphone", (micErr && micErr.name) || "Error", msg);
        return;
      }
    }

    if (state !== "starting") {
      releaseMediaResources();
      return;
    }

    refreshDevices();

    var videoTrack = mediaStream.getVideoTracks()[0] || null;
    var audioTrack = mediaStream.getAudioTracks()[0] || null;
    if (!videoTrack) {
      audioOnly = true;
    }
    if (!audioTrack) {
      failStarting("microphone", "NotFoundError", "No microphone track was received.");
      return;
    }

    audioTrack.addEventListener("unmute", tryPromoteToLive);
    setupAnalyser(audioTrack);

    if (!audioOnly && videoTrack) {
      previewStream = new MediaStream([videoTrack]);
      previewVideo.muted = true;
      previewVideo.autoplay = true;
      previewVideo.playsInline = true;
      previewVideo.controls = false;
      previewVideo.srcObject = previewStream;
      previewVideo.onplaying = function () {
        videoPlaying = true;
        tryPromoteToLive();
      };
      previewVideo.play().catch(function () {});
    }

    selectedMime = pickMimeType(audioOnly);
    var recOpts = {};
    if (selectedMime) recOpts.mimeType = selectedMime;
    if (!audioOnly) recOpts.videoBitsPerSecond = 1500000;
    recOpts.audioBitsPerSecond = 64000;

    try {
      recorder = new MediaRecorder(mediaStream, recOpts);
    } catch (recInitErr) {
      failStarting("recorder", (recInitErr && recInitErr.name) || "RecorderError", "Could not initialize MediaRecorder: " + (recInitErr && recInitErr.message));
      return;
    }

    recorder.ondataavailable = function (ev) {
      if (ev.data && ev.data.size > 0) {
        recordedChunks.push(ev.data);
      }
    };

    recorder.onerror = function (ev) {
      var errObj = ev && ev.error;
      failStarting("recorder", (errObj && errObj.name) || "RecorderError", "MediaRecorder error: " + ((errObj && errObj.message) || "recording failed"));
    };

    recorder.onstart = function () {
      recStarted = true;
      recStartPerf = performance.now();
      tryPromoteToLive();
    };

    recorder.onstop = function () {
      var stopPerf = performance.now();
      var measuredMs = recStarted ? Math.max(0, Math.round(stopPerf - recStartPerf)) : 0;
      var finalMime = (recorder && recorder.mimeType) || selectedMime || "video/webm";
      var stoppedId = activeSessionId || makeUuid();
      var chunksCopy = recordedChunks.slice();
      var wasAudioOnly = audioOnly;
      var savedCamNote = camNote;

      releaseMediaResources();
      recorder = null;
      recordedChunks = [];

      var blob = new Blob(chunksCopy, { type: finalMime });
      if (blob.size === 0) {
        state = "idle";
        setNotice("Session stopped before audio data was captured.", "warn");
        renderUI();
        sendValue({
          id: stoppedId,
          event: "error",
          part: "cancelled",
          name: "EmptyRecording",
          message: "Session stopped before audio data was captured.",
        });
        return;
      }

      var reader = new FileReader();
      reader.onloadend = function () {
        var dataUrl = typeof reader.result === "string" ? reader.result : "";
        var marker = ";base64,";
        var markerIdx = dataUrl.indexOf(marker);
        var b64 = "";
        if (markerIdx >= 0) {
          b64 = dataUrl.slice(markerIdx + marker.length);
        } else {
          var comma = dataUrl.indexOf(",");
          b64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
        }
        state = "idle";
        renderUI();
        sendValue({
          id: stoppedId,
          event: "stopped",
          mime: finalMime,
          duration_ms: measuredMs,
          size: blob.size,
          b64: b64,
          audio_only: wasAudioOnly,
          cam_note: savedCamNote,
        });
      };
      reader.readAsDataURL(blob);
    };

    try {
      recorder.start(1000);
    } catch (startErr) {
      failStarting("recorder", (startErr && startErr.name) || "StartError", "Could not start recording: " + (startErr && startErr.message));
    }
  }

  function stopInterview(cancelledBeforeStart) {
    cleanupTimers();
    if (state === "starting" && (!recorder || recorder.state === "inactive")) {
      var cancelId = activeSessionId || makeUuid();
      releaseMediaResources();
      recorder = null;
      recordedChunks = [];
      state = "idle";
      setNotice("Session stopped before media started.", "warn");
      renderUI();
      sendValue({
        id: cancelId,
        event: "error",
        part: "cancelled",
        name: "AbortError",
        message: "Session stopped before media started.",
      });
      return;
    }

    if (recorder && recorder.state !== "inactive") {
      state = "stopping";
      renderUI();
      try {
        recorder.stop();
      } catch (e) {
        failStarting("recorder", (e && e.name) || "StopError", "Could not stop recorder cleanly.");
      }
      return;
    }

    if (cancelledBeforeStart) {
      releaseMediaResources();
      state = "idle";
      renderUI();
    }
  }

  primaryBtn.addEventListener("click", function () {
    if (state === "idle" || state === "error") {
      startInterview();
    } else if (state === "starting" || state === "live") {
      stopInterview(false);
    }
  });

  deviceDrawer.addEventListener("toggle", function () {
    syncHeight();
  });

  window.addEventListener("pagehide", releaseMediaResources);
  window.addEventListener("beforeunload", releaseMediaResources);

  window.addEventListener("message", function (event) {
    var data = event.data;
    if (!data || data.type !== "streamlit:render") return;
    var args = data.args || {};
    if (typeof args.max_duration_s === "number" && args.max_duration_s > 0) {
      maxDurationS = args.max_duration_s;
    }
    if (typeof args.reset_nonce === "number") {
      if (lastResetNonce === null) {
        lastResetNonce = args.reset_nonce;
      } else if (args.reset_nonce !== lastResetNonce) {
        lastResetNonce = args.reset_nonce;
        releaseMediaResources();
        recorder = null;
        recordedChunks = [];
        state = "idle";
        setNotice("", "");
        renderUI();
      }
    }
    syncHeight();
  });

  if (window.ResizeObserver) {
    var ro = new ResizeObserver(function () { syncHeight(); });
    ro.observe(root);
  }

  renderUI();
  postMsg("streamlit:componentReady", { apiVersion: 1 });
  syncHeight();
})();
