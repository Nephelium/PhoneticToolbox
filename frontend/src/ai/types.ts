export type AiPermissionMode='analyze_only'|'takeover';
export type AiConnectionMode='api'|'agent';
export type AiProtocol='openai_compatible'|'anthropic'|'gemini';

export interface AiProviderPreset {
  id:string;
  protocol:AiProtocol;
  baseUrl:string;
  model:string;
}

export interface AiPublicConfig {
  connectionMode:AiConnectionMode;
  preset:string;
  protocol:AiProtocol;
  baseUrl:string;
  model:string;
  hasApiKey:boolean;
  apiKeyMask:string;
  temperature:number;
  maxTokens:number;
  systemPrompt:string;
  sendScreenshot:boolean;
  timeoutSec:number;
  agentAutoStart:boolean;
  agentPreferredPort:number;
  presets:AiProviderPreset[];
}

export interface AiAgentStatus {
  running:boolean;
  port:number;
  baseUrl:string;
  mcpUrl:string;
  token:string;
  discoveryPath:string;
  permissionMode:AiPermissionMode;
  startedAt:string;
  unreadInboxCount:number;
  inboxCount:number;
  locale?:string;
  universalPrompt?:string;
  mcpConfig?:string;
  pythonOneLiner?:string;
}

export interface AiStatePayload {
  config:AiPublicConfig;
  permissionMode:AiPermissionMode;
  agent:AiAgentStatus;
}

export interface AiControlDescriptor {
  controlId:string;
  tag:string;
  type?:string;
  role?:string;
  label:string;
  value?:string|boolean|number;
  disabled?:boolean;
  options?:Array<{value:string;label:string}>;
}

export interface AiModuleContext {
  moduleId:string;
  moduleTitle:string;
  summary?:string;
  metrics?:Record<string,unknown>;
  params?:Record<string,unknown>;
  diagnostics?:string[];
}

export interface AiContextSnapshot {
  capturedAt:string;
  moduleId:string;
  moduleTitle:string;
  activeTabId?:string;
  openTabs:Array<{id:string;title:string}>;
  theme:string;
  palette:string;
  locale:string;
  permissionMode:AiPermissionMode;
  summary:string;
  metrics:Record<string,unknown>;
  params:Record<string,unknown>;
  diagnostics:string[];
  visibleHeadings:string[];
  controls:AiControlDescriptor[];
  visibleTextExcerpt:string;
}

export interface AiToolCall {
  id:string;
  name:string;
  arguments:Record<string,unknown>;
}

export interface AiActionLogEntry {
  id:string;
  source:'api'|'agent';
  name:string;
  arguments:Record<string,unknown>;
  ok:boolean;
  error?:string;
  message:string;
  timestamp:number;
}

export interface AiChatMessage {
  id:string;
  role:'user'|'assistant'|'system';
  text:string;
  createdAt:number;
  source?:AiConnectionMode;
  moduleId?:string;
  moduleTitle?:string;
  screenshotAttached?:boolean;
  actionLogs?:AiActionLogEntry[];
  pending?:boolean;
  error?:boolean;
}

export interface AiChatTurnResponse {
  protocol:AiProtocol;
  model:string;
  text:string;
  toolCalls:AiToolCall[];
  permissionMode:AiPermissionMode;
  elapsedMs:number;
}

export interface AiAgentReplyEvent {
  id:string;
  replyToId:string;
  markdown:string;
  agentName:string;
  createdAt:string;
}

export interface AiAgentActionEvent {
  actionId:string;
  source:'agent';
  name:string;
  arguments:Record<string,unknown>;
}

export interface AiAppControlCallbacks {
  openTarget:(target:string)=>Promise<{ok:boolean;message:string}>| {ok:boolean;message:string};
  setSetting:(args:{theme?:string;palette?:string;locale?:string;settingsSection?:string})=>Promise<{ok:boolean;message:string}>| {ok:boolean;message:string};
  getDiagnostics:()=>string[];
}
