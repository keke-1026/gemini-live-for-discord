import 'dotenv/config';
import { PassThrough } from 'node:stream';
import { Client, GatewayIntentBits, SlashCommandBuilder } from 'discord.js';
import {
  AudioPlayerStatus,
  EndBehaviorType,
  NoSubscriberBehavior,
  StreamType,
  VoiceConnectionStatus,
  createAudioPlayer,
  createAudioResource,
  entersState,
  joinVoiceChannel,
} from '@discordjs/voice';
import prism from 'prism-media';
import { GoogleGenAI, Modality } from '@google/genai';

const DISCORD_TOKEN = process.env.DISCORD_TOKEN;
const DISCORD_GUILD_ID = process.env.DISCORD_GUILD_ID;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-live-1';
const GEMINI_VOICE = process.env.GEMINI_VOICE || 'Aoede';
const GEMINI_STT_MODEL = process.env.GEMINI_STT_MODEL || 'gemini-transcribe-1';
const GEMINI_STT_LANG = process.env.GEMINI_STT_LANG || 'ja-JP';

// 聞き間違いやすい固有名詞や身内ワードがあればここに追加（最大1000語）
const STT_CUSTOM_VOCABULARY = [];

// 発話の録音・ノイズ除去・キュー設定
const AFTER_SILENCE_MS = 1200;
const MIN_SPEECH_MS = 500;
const MAX_SPEECH_MS = 60_000;
const INPUT_SAMPLE_RATE = 16000;
const INPUT_BYTES_PER_SECOND = INPUT_SAMPLE_RATE * 2;
const MIN_SPEECH_BYTES = Math.floor((INPUT_BYTES_PER_SECOND * MIN_SPEECH_MS) / 1000);
const MAX_SPEECH_BYTES = Math.floor((INPUT_BYTES_PER_SECOND * MAX_SPEECH_MS) / 1000);

const rawNoiseRms = process.env.NOISE_RMS_THRESHOLD?.trim();
const NOISE_RMS_THRESHOLD =
  rawNoiseRms && Number.isFinite(Number(rawNoiseRms)) && Number(rawNoiseRms) >= 0
    ? Number(rawNoiseRms)
    : 500;

const rawMinVoicedMs = process.env.MIN_VOICED_MS?.trim();
const MIN_VOICED_MS =
  rawMinVoicedMs && Number.isFinite(Number(rawMinVoicedMs)) && Number(rawMinVoicedMs) >= 0
    ? Number(rawMinVoicedMs)
    : 500;

const MAX_QUEUE_SIZE = 3;
const RESPONSE_TIMEOUT_MS = 25_000;
const MAX_RECONNECT_ATTEMPTS = 5;

function formatTimestamp() {
  const now = new Date();
  const y = now.getFullYear();
  const mo = String(now.getMonth() + 1).padStart(2, '0');
  const d = String(now.getDate()).padStart(2, '0');
  const h = String(now.getHours()).padStart(2, '0');
  const mi = String(now.getMinutes()).padStart(2, '0');
  const s = String(now.getSeconds()).padStart(2, '0');
  const ms = String(now.getMilliseconds()).padStart(3, '0');
  return `${y}-${mo}-${d} ${h}:${mi}:${s}.${ms}`;
}

function logInfo(scope, message) {
  console.log(`[${formatTimestamp()}] [情報] [${scope}] ${message}`);
}

function logWarn(scope, message) {
  console.warn(`[${formatTimestamp()}] [警告] [${scope}] ${message}`);
}

function logError(scope, message, err) {
  const detail = err ? ` | 詳細: ${formatError(err)}` : '';
  console.error(`[${formatTimestamp()}] [エラー] [${scope}] ${message}${detail}`);
}

function formatError(err) {
  if (!err) return '詳細なし';
  if (typeof err === 'string') return err;
  const parts = [];
  if (err.status !== undefined) parts.push(`status=${err.status}`);
  if (err.code !== undefined) parts.push(`code=${err.code}`);
  if (err.name) parts.push(`name=${err.name}`);
  if (err.message) parts.push(`message=${err.message}`);
  if (parts.length === 0) {
    try {
      return JSON.stringify(err);
    } catch {
      return String(err);
    }
  }
  return parts.join(', ');
}

if (!DISCORD_TOKEN || !GEMINI_API_KEY) {
  logError('起動', 'DISCORD_TOKEN と GEMINI_API_KEY を .env に設定してください。');
  process.exit(1);
}

// 固定システムプロンプト
const SYSTEM_PROMPT = [
  'あなたはDiscordのボイスチャンネルに参加している音声アシスタントです。',
  '通話のテンポを保つため、自然な日本語の話し言葉で、原則1〜3文程度で簡潔に返答してください。詳しく説明してほしいと言われた時だけ長く話して構いません。',
  'マークダウン記号、箇条書きの読み上げ、URL、絵文字などの表現は使わず、耳で聞いて分かりやすい表現にしてください。',
  '最新情報や分からない事実を聞かれた場合はGoogle検索を使って確認してください。それでも確認できない場合は推測で答えず、分からないと正直に伝えてください。',
  '入力テキストは音声の文字起こし結果です。少し不自然だったり意味が取りづらかったりした時は、無理に推測せず短く聞き返してください。',
].join('\n');

const COMMANDS = [
  new SlashCommandBuilder()
    .setName('gljoin')
    .setDescription('ボイスチャンネルに参加してGemini Live音声会話を開始します'),
  new SlashCommandBuilder()
    .setName('glleave')
    .setDescription('ボイスチャンネルから退出してセッションを終了します'),
].map((command) => command.toJSON());

// Live API および Interactions API（gemini-transcribe-1）は v1beta 指定を使用
const ai = new GoogleGenAI({
  apiKey: GEMINI_API_KEY,
  httpOptions: { apiVersion: 'v1beta' },
});

const client = new Client({
  intents: [
    GatewayIntentBits.Guilds,
    GatewayIntentBits.GuildVoiceStates,
  ],
});

// guildId ごとの状態管理
const guildStates = new Map();

/**
 * 48kHz mono s16le -> 16kHz mono s16le (3:1 平均ダウンサンプリング)
 */
function createDownsampler48kTo16k() {
  let remainder = Buffer.alloc(0);

  return {
    push(chunk) {
      const combined = remainder.length > 0 ? Buffer.concat([remainder, chunk]) : chunk;
      const usableBytes = combined.length - (combined.length % 6);
      remainder = combined.subarray(usableBytes);

      if (usableBytes === 0) return Buffer.alloc(0);

      const sampleCount = usableBytes / 6;
      const out = Buffer.allocUnsafe(sampleCount * 2);

      for (let i = 0; i < sampleCount; i++) {
        const offset = i * 6;
        const s0 = combined.readInt16LE(offset);
        const s1 = combined.readInt16LE(offset + 2);
        const s2 = combined.readInt16LE(offset + 4);
        out.writeInt16LE(Math.round((s0 + s1 + s2) / 3), i * 2);
      }

      return out;
    },
    reset() {
      remainder = Buffer.alloc(0);
    },
  };
}

/**
 * 24kHz mono s16le -> 48kHz stereo s16le (1:2 線形補間アップサンプリング)
 */
function createUpsampler24kTo48kStereo() {
  let remainder = Buffer.alloc(0);
  let prevSample = 0;

  return {
    push(chunk) {
      const combined = remainder.length > 0 ? Buffer.concat([remainder, chunk]) : chunk;
      const usableBytes = combined.length - (combined.length % 2);
      remainder = combined.subarray(usableBytes);

      if (usableBytes === 0) return Buffer.alloc(0);

      const sampleCount = usableBytes / 2;
      const out = Buffer.allocUnsafe(sampleCount * 8);

      for (let i = 0; i < sampleCount; i++) {
        const cur = combined.readInt16LE(i * 2);
        const mid = (prevSample + cur) >> 1;
        const o = i * 8;
        out.writeInt16LE(mid, o);
        out.writeInt16LE(mid, o + 2);
        out.writeInt16LE(cur, o + 4);
        out.writeInt16LE(cur, o + 6);
        prevSample = cur;
      }

      return out;
    },
    reset() {
      remainder = Buffer.alloc(0);
      prevSample = 0;
    },
  };
}

/**
 * 16bit s16le PCM バッファの RMS（実効値音量）を計算する
 */
function calculatePcmRms(pcmBuffer) {
  const sampleCount = Math.floor(pcmBuffer.length / 2);
  if (sampleCount === 0) return 0;

  let sumSquares = 0;
  for (let i = 0; i < sampleCount; i++) {
    const sample = pcmBuffer.readInt16LE(i * 2);
    sumSquares += sample * sample;
  }
  return Math.sqrt(sumSquares / sampleCount);
}

/**
 * 16kHz / 16bit / モノラル PCM に WAV ヘッダーを付与する
 */
function pcm16kToWavBuffer(pcmBuffer, sampleRate = INPUT_SAMPLE_RATE) {
  const header = Buffer.alloc(44);
  const byteRate = sampleRate * 2;
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + pcmBuffer.length, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(byteRate, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(pcmBuffer.length, 40);
  return Buffer.concat([header, pcmBuffer]);
}

function getMemberLabel(guild, userId) {
  const member = guild?.members?.cache?.get(userId);
  if (!member) return userId;
  return `${member.displayName}(${userId})`;
}

function clearResponseTimer(state) {
  if (state.responseTimer) {
    clearTimeout(state.responseTimer);
    state.responseTimer = null;
  }
}

function processNextInQueue(state) {
  if (
    state.closed ||
    state.isTranscribing ||
    state.waitingGeminiResponse ||
    state.isBotSpeaking ||
    state.reconnecting ||
    !state.session
  ) {
    return;
  }

  while (state.turnQueue.length > 0) {
    const nextItem = state.turnQueue.shift();
    if (
      nextItem.capturedChannelId !== state.channelId ||
      nextItem.capturedVcGeneration !== state.vcGeneration
    ) {
      logWarn(
        state.guildId,
        `キュー内の古い発話を破棄しました (${nextItem.speakerLabel})`
      );
      continue;
    }

    logInfo(
      state.guildId,
      `回答キューから取り出して処理します (${nextItem.speakerLabel}) | 残り待機=${state.turnQueue.length}件`
    );
    transcribeAndSend(state, nextItem);
    return;
  }
}

function sendTextToGemini(state, text, speakerLabel) {
  if (!state.session || state.closed || state.reconnecting) {
    logWarn(state.guildId, `Gemini Live が未接続または再接続中のためテキストを送信できませんでした: "${text}"`);
    return false;
  }

  try {
    state.waitingGeminiResponse = true;
    state.turnAudioChunks = 0;
    state.turnAudioBytes = 0;
    state.turnRequestAt = Date.now();
    clearResponseTimer(state);

    state.responseTimer = setTimeout(() => {
      if (state.closed || !state.waitingGeminiResponse) return;
      logWarn(
        state.guildId,
        `Gemini Live から ${RESPONSE_TIMEOUT_MS / 1000}秒間 応答がなかったため待機状態を解除します。`
      );
      state.waitingGeminiResponse = false;
      state.responseTimer = null;
      processNextInQueue(state);
    }, RESPONSE_TIMEOUT_MS);

    logInfo(state.guildId, `Gemini Live へテキスト送信 (${speakerLabel}): "${text}"`);
    state.session.sendClientContent({
      turns: [
        {
          role: 'user',
          parts: [{ text }],
        },
      ],
      turnComplete: true,
    });
    logInfo(state.guildId, 'Gemini Live へのテキスト送信完了。応答音声を待機しています。');
    return true;
  } catch (err) {
    clearResponseTimer(state);
    state.waitingGeminiResponse = false;
    logError(state.guildId, 'Gemini Live へのテキスト送信エラー', err);
    return false;
  }
}

async function transcribeAndSend(state, item) {
  const {
    pcm16kBuffer,
    speakerLabel,
    durationMs,
    voicedMs,
    maxRms,
    avgRms,
    capturedChannelId,
    capturedVcGeneration,
  } = item;

  if (state.closed || state.isBotSpeaking) {
    logInfo(state.guildId, `スキップ: 終了済みまたはBot発話中のため文字起こしを行いません (${speakerLabel})`);
    return;
  }

  const wavBuffer = pcm16kToWavBuffer(pcm16kBuffer);
  const wavKb = (wavBuffer.length / 1024).toFixed(1);
  const sttStartAt = Date.now();

  state.isTranscribing = true;
  logInfo(
    state.guildId,
    `文字起こし開始 (${speakerLabel}) | モデル=${GEMINI_STT_MODEL} | 言語=${GEMINI_STT_LANG} | 録音=${durationMs}ms | 有効音声=${voicedMs}ms | 最大RMS=${maxRms} | 平均RMS=${avgRms} | WAV=${wavKb}KB`
  );

  try {
    const transcriptionConfig = {
      language_codes: GEMINI_STT_LANG ? [GEMINI_STT_LANG] : [],
      // mode は未指定で verbatim（逐語）になり、音声編集コマンドとしての誤解釈を避けられる
    };
    if (STT_CUSTOM_VOCABULARY.length > 0) {
      transcriptionConfig.custom_vocabulary = STT_CUSTOM_VOCABULARY;
    }

    const res = await ai.interactions.create({
      model: GEMINI_STT_MODEL,
      store: false,
      input: [
        {
          type: 'audio',
          data: wavBuffer.toString('base64'),
          mime_type: 'audio/wav',
        },
      ],
      generation_config: {
        transcription_config: transcriptionConfig,
      },
    });

    const elapsedMs = Date.now() - sttStartAt;
    const statusText = res?.status ?? '不明';
    const inTokens = res?.usage?.total_input_tokens ?? '不明';
    const outTokens = res?.usage?.total_output_tokens ?? '不明';
    const transcript = (res?.output_text ?? '').trim();

    logInfo(
      state.guildId,
      `文字起こし応答受信 | 所要=${elapsedMs}ms | status=${statusText} | 入力トークン=${inTokens} | 出力トークン=${outTokens}`
    );

    if (state.closed) {
      logInfo(state.guildId, '文字起こし完了時点で退出済みだったため送信を破棄しました。');
      return;
    }
    if (state.channelId !== capturedChannelId || state.vcGeneration !== capturedVcGeneration) {
      logWarn(
        state.guildId,
        `文字起こし中にVC移動またはセッション切替が発生したため、結果を破棄しました: "${transcript}"`
      );
      return;
    }
    if (state.isBotSpeaking) {
      logInfo(state.guildId, `文字起こし完了時点でBot再生中だったため送信を破棄しました (${speakerLabel})`);
      return;
    }
    if (!transcript) {
      logInfo(state.guildId, `文字起こし結果が空だったため、スキップして次へ進みます (${speakerLabel})`);
      return;
    }
    if (!/[\p{L}\p{N}]/u.test(transcript)) {
      logInfo(
        state.guildId,
        `文字起こし結果が記号のみだったため、スキップして次へ進みます (${speakerLabel}): "${transcript}"`
      );
      return;
    }

    logInfo(state.guildId, `認識テキスト (${speakerLabel}): "${transcript}"`);
    sendTextToGemini(state, transcript, speakerLabel);
  } catch (err) {
    const elapsedMs = Date.now() - sttStartAt;
    logError(state.guildId, `文字起こし失敗 (${speakerLabel}, 所要=${elapsedMs}ms)`, err);
  } finally {
    state.isTranscribing = false;
    logInfo(state.guildId, '文字起こし処理フラグを解除しました。');
    if (!state.closed && !state.waitingGeminiResponse && !state.isBotSpeaking) {
      processNextInQueue(state);
    }
  }
}

function ensureOutputStream(state) {
  if (state.outputStream && !state.outputStream.destroyed && !state.outputStream.writableEnded) {
    return state.outputStream;
  }
  const stream = new PassThrough();
  stream.on('error', (err) => {
    logWarn(state.guildId, `出力ストリームエラー: ${formatError(err)}`);
  });
  const resource = createAudioResource(stream, { inputType: StreamType.Raw });
  state.outputStream = stream;
  state.player.play(resource);
  logInfo(state.guildId, 'Discord AudioPlayer への音声再生ストリームを開始しました。');
  return stream;
}

function stopPlayback(state) {
  clearResponseTimer(state);
  state.waitingGeminiResponse = false;
  state.upsampler.reset();
  if (state.outputStream && !state.outputStream.destroyed) {
    state.outputStream.destroy();
  }
  state.outputStream = null;
  if (state.isBotSpeaking) {
    logInfo(state.guildId, 'Botの音声再生を強制停止し、待機状態に戻します。');
  }
  state.isBotSpeaking = false;
  state.player.stop(true);
  if (!state.closed) {
    processNextInQueue(state);
  }
}

function endPlaybackGracefully(state) {
  clearResponseTimer(state);
  state.waitingGeminiResponse = false;
  state.upsampler.reset();
  if (state.outputStream && !state.outputStream.destroyed && !state.outputStream.writableEnded) {
    state.outputStream.end();
    logInfo(state.guildId, '応答音声の書き込みを完了し、バッファ再生の終了を待っています。');
  }
  state.outputStream = null;
  if (state.player.state.status === AudioPlayerStatus.Idle) {
    if (state.isBotSpeaking) {
      state.isBotSpeaking = false;
      logInfo(state.guildId, '再生待機状態（Idle）を確認したため、次の発話受付を再開します。');
    }
    processNextInQueue(state);
  }
}

function stopAllSpeakers(state, reason = '停止') {
  if (state.activeRecorders.size === 0) return;
  const recorders = [...state.activeRecorders.entries()];
  state.activeRecorders.clear();

  for (const [userId, recorder] of recorders) {
    logInfo(state.guildId, `発話録音ストリームを中断します (${reason}, userId=${userId})`);
    recorder.cancel(reason);
  }
}

function closeGeminiSessionOnly(state) {
  clearResponseTimer(state);
  state.waitingGeminiResponse = false;
  state.sessionToken += 1;
  if (state.session) {
    logInfo(state.guildId, '既存の Gemini Live セッションを閉じます。');
    try {
      state.session.close();
    } catch (err) {
      logWarn(state.guildId, `セッションクローズ時の例外: ${formatError(err)}`);
    }
    state.session = null;
  }
}

async function connectGemini(state) {
  if (state.closed) return;

  closeGeminiSessionOnly(state);
  const myToken = state.sessionToken;
  const isResume = Boolean(state.resumptionHandle);
  const connectStartAt = Date.now();

  logInfo(
    state.guildId,
    `Gemini Live 接続開始 | モデル=${GEMINI_MODEL} | 音声=${GEMINI_VOICE} | Google検索=ON | モード=${isResume ? 'セッション再開' : '新規セッション'}`
  );

  const config = {
    responseModalities: [Modality.AUDIO],
    systemInstruction: {
      parts: [{ text: SYSTEM_PROMPT }],
    },
    speechConfig: {
      voiceConfig: {
        prebuiltVoiceConfig: { voiceName: GEMINI_VOICE },
      },
    },
    tools: [{ googleSearch: {} }],
    contextWindowCompression: { slidingWindow: {} },
    sessionResumption: state.resumptionHandle
      ? { handle: state.resumptionHandle }
      : {},
  };

  let session;
  try {
    session = await ai.live.connect({
      model: GEMINI_MODEL,
      config,
      callbacks: {
        onopen: () => {
          if (state.closed || myToken !== state.sessionToken) return;
          state.reconnectAttempts = 0;
          state.reconnecting = false;
          logInfo(
            state.guildId,
            `Gemini Live 接続完了 (${GEMINI_MODEL}, 所要=${Date.now() - connectStartAt}ms)`
          );
        },
        onmessage: (message) => {
          if (state.closed || myToken !== state.sessionToken) return;

          if (message.sessionResumptionUpdate?.newHandle) {
            state.resumptionHandle = message.sessionResumptionUpdate.newHandle;
            logInfo(
              state.guildId,
              `セッション再開ハンドルを更新しました (resumable=${message.sessionResumptionUpdate.resumable ?? '不明'})`
            );
          }

          if (message.goAway) {
            const timeLeft = message.goAway.timeLeft ?? '不明';
            logWarn(
              state.guildId,
              `GoAway 通知を受信しました (残り=${timeLeft})。同一VC内でセッションを再開します。`
            );
            endPlaybackGracefully(state);
            scheduleGeminiReconnect(state, true);
            return;
          }

          const serverContent = message.serverContent;
          if (!serverContent) return;

          // 割り込み無効のため、再生は止めずにそのまま最後まで流す
          if (serverContent.interrupted) {
            logWarn(state.guildId, 'サーバーから interrupted を受信しましたが、割り込み無効のため再生を継続します。');
            return;
          }

          if (serverContent.groundingMetadata) {
            const queries = serverContent.groundingMetadata.webSearchQueries ?? [];
            const chunks = serverContent.groundingMetadata.groundingChunks ?? [];
            const sources = chunks
              .map((chunk) => chunk?.web?.title || chunk?.web?.uri)
              .filter(Boolean);
            logInfo(
              state.guildId,
              `Google検索結果を受信 | クエリ=${queries.length > 0 ? queries.join(', ') : 'なし'} | 参照=${sources.length > 0 ? sources.join(' / ') : `${chunks.length}件`}`
            );
          }

          if (serverContent.outputTranscription?.text) {
            logInfo(state.guildId, `Gemini 応答字幕: "${serverContent.outputTranscription.text}"`);
          }

          const parts = serverContent.modelTurn?.parts ?? [];
          for (const part of parts) {
            if (part.text) {
              logInfo(state.guildId, `Gemini 応答テキストパート: "${part.text}"`);
            }
            const inline = part.inlineData;
            if (!inline?.data || !inline.mimeType?.startsWith('audio/pcm')) continue;

            const pcm24k = Buffer.from(inline.data, 'base64');
            const pcm48kStereo = state.upsampler.push(pcm24k);
            if (pcm48kStereo.length > 0) {
              if (!state.isBotSpeaking) {
                state.isBotSpeaking = true;
                state.waitingGeminiResponse = false;
                clearResponseTimer(state);
                const latencyMs = state.turnRequestAt ? Date.now() - state.turnRequestAt : -1;
                logInfo(
                  state.guildId,
                  `Gemini 応答音声の受信開始 (送信から初音まで=${latencyMs >= 0 ? `${latencyMs}ms` : '不明'})`
                );
                stopAllSpeakers(state, 'Bot応答開始');
              }
              state.turnAudioChunks += 1;
              state.turnAudioBytes += pcm24k.length;
              const out = ensureOutputStream(state);
              out.write(pcm48kStereo);
            }
          }

          if (serverContent.turnComplete) {
            const audioSec = (state.turnAudioBytes / (24000 * 2)).toFixed(2);
            logInfo(
              state.guildId,
              `Gemini 応答ターン完了 | チャンク数=${state.turnAudioChunks} | 24kHz PCM=${(state.turnAudioBytes / 1024).toFixed(1)}KB | 約${audioSec}秒`
            );
            state.turnAudioChunks = 0;
            state.turnAudioBytes = 0;
            state.turnRequestAt = 0;
            endPlaybackGracefully(state);
          }
        },
        onerror: (err) => {
          if (state.closed || myToken !== state.sessionToken) return;
          logError(state.guildId, 'Gemini Live WebSocket エラー', err);
        },
        onclose: (event) => {
          if (state.closed || myToken !== state.sessionToken) return;
          const code = event?.code ?? '不明';
          const reason = event?.reason || '理由なし';
          logWarn(state.guildId, `Gemini Live 切断 | code=${code} | reason=${reason}`);
          state.session = null;
          endPlaybackGracefully(state);
          if (!state.reconnecting) {
            scheduleGeminiReconnect(state, true);
          }
        },
      },
    });
  } catch (err) {
    logError(state.guildId, 'Gemini Live 接続失敗', err);
    scheduleGeminiReconnect(state, true);
    return;
  }

  if (state.closed || myToken !== state.sessionToken) {
    logInfo(state.guildId, '接続完了前に別セッションへ切り替わったため、古い接続を閉じます。');
    try {
      session.close();
    } catch {}
    return;
  }

  state.session = session;
  processNextInQueue(state);
}

function scheduleGeminiReconnect(state, preserveContext) {
  if (state.closed || state.reconnecting) return;

  if (!preserveContext) {
    state.resumptionHandle = null;
  }

  if (state.reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
    logError(state.guildId, `再接続が上限回数(${MAX_RECONNECT_ATTEMPTS}回)に達したため、VCから退出します。`);
    cleanupGuild(state.guildId);
    return;
  }

  state.reconnecting = true;
  state.reconnectAttempts += 1;
  const delayMs = 1000 * state.reconnectAttempts;
  logWarn(
    state.guildId,
    `Gemini Live を ${delayMs}ms 後に再接続します (${state.reconnectAttempts}/${MAX_RECONNECT_ATTEMPTS}回目, 文脈保持=${preserveContext ? 'あり' : 'なし'})`
  );

  setTimeout(async () => {
    if (state.closed) return;
    await connectGemini(state);
    state.reconnecting = false;
    processNextInQueue(state);
  }, delayMs);
}

function resetGeminiSessionForNewVC(state) {
  if (state.closed) return;
  logInfo(state.guildId, `VC移動を検知しました (新チャンネルID=${state.channelId})。セッションを新規作成しキューを破棄します。`);
  state.vcGeneration += 1;
  state.turnQueue = [];
  stopAllSpeakers(state, 'VC移動');
  stopPlayback(state);
  state.resumptionHandle = null;
  state.reconnectAttempts = 0;
  state.reconnecting = false;
  connectGemini(state);
}

function cleanupGuild(guildId) {
  const state = guildStates.get(guildId);
  if (!state) return;

  logInfo(guildId, 'クリーンアップを開始します（録音・キュー・再生・Geminiセッション・VC接続を破棄）。');
  state.closed = true;
  state.vcGeneration += 1;
  state.turnQueue = [];
  state.resumptionHandle = null;
  guildStates.delete(guildId);

  stopAllSpeakers(state, '退出クリーンアップ');
  stopPlayback(state);
  closeGeminiSessionOnly(state);

  try {
    state.connection.destroy();
  } catch (err) {
    logWarn(guildId, `VC接続破棄時の例外: ${formatError(err)}`);
  }

  logInfo(guildId, 'セッションを破棄し、VCから退出しました。');
}

function attachVoiceReceiver(state, guild) {
  const receiver = state.connection.receiver;
  logInfo(state.guildId, 'VC音声受信リスナー（ユーザー別同時録音）を登録しました。');

  receiver.speaking.on('start', (userId) => {
    if (userId === client.user?.id) return;
    const speakerLabel = getMemberLabel(guild, userId);

    if (state.closed) {
      logInfo(state.guildId, `発話スキップ (${speakerLabel}): 退出処理中`);
      return;
    }
    if (state.isBotSpeaking) {
      logInfo(state.guildId, `発話スキップ (${speakerLabel}): Botが再生中のため`);
      return;
    }
    if (state.activeRecorders.has(userId)) {
      return;
    }

    const capturedChannelId = state.channelId;
    const capturedVcGeneration = state.vcGeneration;

    logInfo(
      state.guildId,
      `発話を検知、録音を開始しました: ${speakerLabel} (同時録音=${state.activeRecorders.size + 1}人, 無音終了=${AFTER_SILENCE_MS}ms)`
    );

    const opusStream = receiver.subscribe(userId, {
      end: {
        behavior: EndBehaviorType.AfterSilence,
        duration: AFTER_SILENCE_MS,
      },
    });

    const decoder = new prism.opus.Decoder({
      rate: 48000,
      channels: 1,
      frameSize: 960,
    });

    const downsampler = createDownsampler48kTo16k();
    const pcmChunks = [];
    let totalBytes = 0;
    let voicedBytes = 0;
    let weightedRmsSum = 0;
    let maxRms = 0;
    let packetCount = 0;
    let ended = false;
    let cancelled = false;
    const startedAt = Date.now();

    const finish = (reason = '録音終了') => {
      if (ended) return;
      ended = true;

      if (state.activeRecorders.get(userId)?.opusStream === opusStream) {
        state.activeRecorders.delete(userId);
      }

      downsampler.reset();
      if (!opusStream.destroyed) opusStream.destroy();
      if (!decoder.destroyed) decoder.destroy();

      const elapsedMs = Date.now() - startedAt;
      const pcmDurationMs = Math.round((totalBytes / INPUT_BYTES_PER_SECOND) * 1000);
      const voicedMs = Math.round((voicedBytes / INPUT_BYTES_PER_SECOND) * 1000);
      const avgRms = totalBytes > 0 ? Math.round(weightedRmsSum / totalBytes) : 0;
      const roundedMaxRms = Math.round(maxRms);

      logInfo(
        state.guildId,
        `録音完了 (${speakerLabel}) | 理由=${reason} | パケット=${packetCount} | 音声長=${pcmDurationMs}ms | 有効音声=${voicedMs}ms | 最大RMS=${roundedMaxRms} | 平均RMS=${avgRms} | しきい値=${NOISE_RMS_THRESHOLD} | 経過=${elapsedMs}ms | 16kHz PCM=${(totalBytes / 1024).toFixed(1)}KB`
      );

      if (
        cancelled ||
        state.closed ||
        state.isBotSpeaking ||
        state.channelId !== capturedChannelId ||
        state.vcGeneration !== capturedVcGeneration
      ) {
        logInfo(
          state.guildId,
          `録音データ破棄 (${speakerLabel}): cancelled=${cancelled}, closed=${state.closed}, botSpeaking=${state.isBotSpeaking}`
        );
        return;
      }
      if (totalBytes < MIN_SPEECH_BYTES) {
        logInfo(
          state.guildId,
          `録音データ破棄 (${speakerLabel}): 短すぎるため無視しました (${pcmDurationMs}ms < ${MIN_SPEECH_MS}ms)`
        );
        return;
      }
      if (voicedMs < MIN_VOICED_MS) {
        logInfo(
          state.guildId,
          `録音データ破棄 (${speakerLabel}): ノイズ判定のため無視しました (有効音声=${voicedMs}ms < ${MIN_VOICED_MS}ms, 最大RMS=${roundedMaxRms})`
        );
        return;
      }
      if (state.turnQueue.length >= MAX_QUEUE_SIZE) {
        logWarn(
          state.guildId,
          `録音データ破棄 (${speakerLabel}): 回答キューが上限(${MAX_QUEUE_SIZE}件)に達しているためスキップしました`
        );
        return;
      }

      state.turnQueue.push({
        pcm16kBuffer: Buffer.concat(pcmChunks),
        userId,
        speakerLabel,
        durationMs: pcmDurationMs,
        voicedMs,
        maxRms: roundedMaxRms,
        avgRms,
        capturedChannelId,
        capturedVcGeneration,
        enqueuedAt: Date.now(),
      });
      logInfo(
        state.guildId,
        `回答キューに追加 (${speakerLabel}) | 待機件数=${state.turnQueue.length}/${MAX_QUEUE_SIZE}`
      );
      processNextInQueue(state);
    };

    const cancel = (reason) => {
      cancelled = true;
      finish(reason);
    };

    state.activeRecorders.set(userId, { opusStream, decoder, cancel });

    opusStream.on('error', (err) => {
      logError(state.guildId, `Opus受信ストリームエラー (${speakerLabel})`, err);
      finish('Opusエラー');
    });
    decoder.on('error', (err) => {
      logError(state.guildId, `Opusデコーダーエラー (${speakerLabel})`, err);
      finish('デコーダーエラー');
    });

    decoder.on('data', (pcm48k) => {
      if (ended || cancelled || state.closed) return;
      const pcm16k = downsampler.push(pcm48k);
      if (pcm16k.length === 0) return;

      const chunkRms = calculatePcmRms(pcm16k);
      weightedRmsSum += chunkRms * pcm16k.length;
      if (chunkRms > maxRms) maxRms = chunkRms;
      if (chunkRms >= NOISE_RMS_THRESHOLD) {
        voicedBytes += pcm16k.length;
      }

      packetCount += 1;
      pcmChunks.push(pcm16k);
      totalBytes += pcm16k.length;

      if (totalBytes >= MAX_SPEECH_BYTES) {
        logWarn(state.guildId, `録音時間が上限(${MAX_SPEECH_MS / 1000}秒)に達したため、ここで確定します (${speakerLabel})`);
        finish('上限時間到達');
      }
    });

    decoder.on('end', () => finish('デコーダー終了'));
    opusStream.on('close', () => finish('ストリーム終了'));

    opusStream.pipe(decoder);
  });
}

async function joinAndStart(interaction) {
  const guild = interaction.guild;
  const guildId = guild.id;
  const userLabel = interaction.member?.displayName || interaction.user.tag;
  const voiceChannel = interaction.member?.voice?.channel;

  logInfo(guildId, `/gljoin 受信 | 実行者=${userLabel}(${interaction.user.id}) | サーバー=${guild.name}`);

  if (!voiceChannel) {
    logWarn(guildId, `/gljoin 拒否: 実行者(${userLabel})がVCに参加していません。`);
    await interaction.reply('先にボイスチャンネルへ参加してから実行してください。');
    return;
  }

  logInfo(guildId, `参加先VC: ${voiceChannel.name}(${voiceChannel.id})`);
  await interaction.deferReply();

  if (guildStates.has(guildId)) {
    logInfo(guildId, '既存セッションが存在するため、先に破棄して新規作成します。');
    cleanupGuild(guildId);
  }

  const connection = joinVoiceChannel({
    channelId: voiceChannel.id,
    guildId,
    adapterCreator: guild.voiceAdapterCreator,
    selfDeaf: false,
    selfMute: false,
  });

  const player = createAudioPlayer({
    behaviors: {
      noSubscriber: NoSubscriberBehavior.Pause,
    },
  });
  connection.subscribe(player);

  const state = {
    guildId,
    channelId: voiceChannel.id,
    vcGeneration: 0,
    connection,
    player,
    session: null,
    sessionToken: 0,
    resumptionHandle: null,
    closed: false,
    reconnecting: false,
    reconnectAttempts: 0,
    outputStream: null,
    isBotSpeaking: false,
    isTranscribing: false,
    waitingGeminiResponse: false,
    responseTimer: null,
    turnAudioChunks: 0,
    turnAudioBytes: 0,
    turnRequestAt: 0,
    upsampler: createUpsampler24kTo48kStereo(),
    activeRecorders: new Map(),
    turnQueue: [],
  };

  connection.on('stateChange', (oldS, newS) => {
    logInfo(guildId, `VC接続状態: ${oldS.status} -> ${newS.status}`);
  });

  player.on('stateChange', (oldS, newS) => {
    logInfo(guildId, `AudioPlayer状態: ${oldS.status} -> ${newS.status}`);
  });

  player.on('error', (err) => {
    logError(guildId, 'AudioPlayer エラー', err);
    stopPlayback(state);
  });

  player.on(AudioPlayerStatus.Idle, () => {
    if (!state.outputStream && state.isBotSpeaking) {
      state.isBotSpeaking = false;
      logInfo(guildId, 'Botの音声再生が完了しました。次の発話受付を再開します。');
      processNextInQueue(state);
    }
  });

  guildStates.set(guildId, state);

  connection.on(VoiceConnectionStatus.Disconnected, async () => {
    logWarn(guildId, 'VCから切断イベントを受信しました。再接続/移動か判定します。');
    try {
      await Promise.race([
        entersState(connection, VoiceConnectionStatus.Signalling, 5_000),
        entersState(connection, VoiceConnectionStatus.Connecting, 5_000),
      ]);
      logInfo(guildId, '一時的な切断またはVC移動のため接続を維持します。');
    } catch {
      logWarn(guildId, 'VC再接続が確認できなかったため退出します。');
      cleanupGuild(guildId);
    }
  });

  try {
    await entersState(connection, VoiceConnectionStatus.Ready, 15_000);
    logInfo(guildId, `VC接続 Ready (${voiceChannel.name})`);
  } catch (err) {
    logError(guildId, 'VC接続タイムアウト(15秒)', err);
    cleanupGuild(guildId);
    await interaction.editReply('ボイスチャンネルへの接続に失敗しました。');
    return;
  }

  attachVoiceReceiver(state, guild);
  await connectGemini(state);

  if (!state.closed) {
    await interaction.editReply(`「${voiceChannel.name}」に参加しました。\`/glleave\` で退出します。`);
  }
}

logInfo(
  '起動',
  `設定確認 | Node=${process.version} | Liveモデル=${GEMINI_MODEL} | 音声=${GEMINI_VOICE} | Google検索=ON | 文字起こし=${GEMINI_STT_MODEL} | 言語=${GEMINI_STT_LANG} | 無音=${AFTER_SILENCE_MS}ms | 最小=${MIN_SPEECH_MS}ms | 有効音声最小=${MIN_VOICED_MS}ms | RMSしきい値=${NOISE_RMS_THRESHOLD} | キュー上限=${MAX_QUEUE_SIZE}件 | 最大=${MAX_SPEECH_MS}ms | カスタム語彙=${STT_CUSTOM_VOCABULARY.length}語 | DISCORD_GUILD_ID=${DISCORD_GUILD_ID ? '設定済み' : '未設定'}`
);

client.once('clientReady', async () => {
  logInfo('Discord', `ログイン完了: ${client.user.tag} (${client.user.id}) | 参加サーバー数=${client.guilds.cache.size}`);

  try {
    if (DISCORD_GUILD_ID) {
      await client.application.commands.set(COMMANDS, DISCORD_GUILD_ID);
      logInfo('Discord', `ギルド(${DISCORD_GUILD_ID})にスラッシュコマンド(/gljoin, /glleave)を登録しました。`);
    } else {
      await client.application.commands.set(COMMANDS);
      logInfo('Discord', 'グローバルにスラッシュコマンド(/gljoin, /glleave)を登録しました。');
    }
  } catch (err) {
    logError('Discord', 'スラッシュコマンド登録エラー', err);
  }
});

client.on('interactionCreate', async (interaction) => {
  if (!interaction.isChatInputCommand() || !interaction.guild) return;

  if (interaction.commandName === 'gljoin') {
    await joinAndStart(interaction);
  } else if (interaction.commandName === 'glleave') {
    const guildId = interaction.guild.id;
    logInfo(guildId, `/glleave 受信 | 実行者=${interaction.member?.displayName || interaction.user.tag}`);
    if (!guildStates.has(guildId)) {
      logInfo(guildId, '/glleave スキップ: ボイスチャンネル未参加');
      await interaction.reply('現在はボイスチャンネルに参加していません。');
      return;
    }
    cleanupGuild(guildId);
    await interaction.reply('ボイスチャンネルから退出しました。');
  }
});

client.on('voiceStateUpdate', (oldState, newState) => {
  const guildId = oldState.guild.id;
  const state = guildStates.get(guildId);
  if (!state) return;

  if (oldState.id === client.user?.id) {
    if (!newState.channelId) {
      logWarn(guildId, 'Bot自身がVCから切断されたため、セッションを破棄します。');
      cleanupGuild(guildId);
      return;
    }
    if (newState.channelId !== state.channelId) {
      state.channelId = newState.channelId;
      resetGeminiSessionForNewVC(state);
      return;
    }
  }

  const channel = oldState.guild.channels.cache.get(state.channelId);
  if (channel && channel.isVoiceBased()) {
    const humanCount = channel.members.filter((m) => !m.user.bot).size;
    if (oldState.channelId !== newState.channelId) {
      logInfo(guildId, `VCメンバー変動 (${channel.name}): 人間 ${humanCount}人`);
    }
    if (humanCount === 0) {
      logInfo(guildId, `VC(${channel.name})に人間がいなくなったため自動退出します。`);
      cleanupGuild(guildId);
    }
  }
});

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    logInfo('終了', `${signal} を受信しました。全セッション(${guildStates.size}件)を終了します。`);
    for (const guildId of [...guildStates.keys()]) {
      cleanupGuild(guildId);
    }
    client.destroy();
    process.exit(0);
  });
}

logInfo('Discord', 'Discord Gateway へのログインを開始します。');
client.login(DISCORD_TOKEN);
