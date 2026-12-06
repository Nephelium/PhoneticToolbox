import type {MessageDescriptor, MessageKey} from '../i18n/index.ts';
import {message, tr} from '../i18n/index.ts';
import {uiErrorMessage} from '../modules/module-localization.ts';
import {isModuleId, type Module, type ModuleId} from './registry.ts';

export type DirtySource = 'm01' | 'workspace' | 'workspace_or_pending' | 'ref' | 'none';
export type SaveMode = 'm01' | 'sync' | 'async' | 'before_close' | 'return_to_tool' | 'blocked_return' | 'none';

export interface ModuleDescriptor {
  id: ModuleId;
  usesGlobalTransport: boolean;
  usesWorkspace: boolean;
  dirtySource: DirtySource;
  saveMode: SaveMode;
  alwaysRunBeforeClose?: boolean;
  alwaysCheckOnLeave?: boolean;
  allowDiscardButton?: boolean;
  statusKey: MessageKey;
  serverStatusKey?: MessageKey;
  closeTitleKey: MessageKey;
  closeBodyKey?: MessageKey;
  closeExtraBodyKey?: MessageKey;
  discardLabelKey?: MessageKey;
  saveLabelKey?: MessageKey;
  saveFailKey: MessageKey;
  saveCatchKey?: MessageKey;
}

export const MODULE_DESCRIPTORS: Record<ModuleId, ModuleDescriptor> = {
  M01: {
    id: 'M01',
    usesGlobalTransport: true,
    usesWorkspace: false,
    dirtySource: 'm01',
    saveMode: 'm01',
    statusKey: 'workbench.parameter_estimation_files_playback_and_tasks',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_local_draft_could_not_be_saved_this_tab',
  },
  M02: {
    id: 'M02',
    usesGlobalTransport: true,
    usesWorkspace: true,
    dirtySource: 'workspace',
    saveMode: 'sync',
    statusKey: 'workbench.parameter_display_original_frames_and_multiple_plots',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_parameter_draft_could_not_be_saved_this_tab',
  },
  M03: {
    id: 'M03',
    usesGlobalTransport: false,
    usesWorkspace: true,
    dirtySource: 'workspace',
    saveMode: 'sync',
    statusKey: 'workbench.egg_contact_quotient_and_glottal_events',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_parameter_draft_could_not_be_saved_this_tab',
  },
  M04: {
    id: 'M04',
    usesGlobalTransport: false,
    usesWorkspace: true,
    dirtySource: 'workspace',
    saveMode: 'sync',
    statusKey: 'workbench.lpc_linear_prediction_spectral_envelope',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_lpc_settings_draft_is_invalid_or_could_not',
  },
  M05: {
    id: 'M05',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'async',
    statusKey: 'workbench.lip_tracking_live_preview_and_video_analysis',
    closeTitleKey: 'workbench.save_the_lip_tracking_results',
    saveFailKey: 'workbench.the_recording_or_results_have_not_been_saved_return',
  },
  M06: {
    id: 'M06',
    usesGlobalTransport: false,
    usesWorkspace: true,
    dirtySource: 'workspace_or_pending',
    saveMode: 'async',
    statusKey: 'workbench.acoustic_synthesis_parameter_curves_and_audio_synthesis',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_acoustic_settings_or_synthesized_results_have_not_been',
  },
  M07: {
    id: 'M07',
    usesGlobalTransport: false,
    usesWorkspace: true,
    dirtySource: 'workspace',
    saveMode: 'sync',
    statusKey: 'workbench.phonation_synthesis_lpc_residual_continua',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_phonation_continuum_draft_has_not_been_saved_complete',
  },
  M08: {
    id: 'M08',
    usesGlobalTransport: false,
    usesWorkspace: true,
    dirtySource: 'workspace',
    saveMode: 'sync',
    statusKey: 'workbench.time_and_pitch_manipulation_f0_editing_and_audio_synthesis',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_time_pitch_draft_could_not_be_saved_this',
  },
  M09: {
    id: 'M09',
    usesGlobalTransport: true,
    usesWorkspace: true,
    dirtySource: 'workspace',
    saveMode: 'return_to_tool',
    statusKey: 'workbench.spectrogram_to_audio_image_reconstruction_and_spectral_drawing',
    closeTitleKey: 'workbench.the_drawing_has_not_been_converted_to_audio',
    closeBodyKey: 'workbench.the_current_drawing_has_not_been_submitted_return_to',
    discardLabelKey: 'workbench.discard_drawing_and_close',
    saveLabelKey: 'workbench.return_to_drawing',
    saveFailKey: 'workbench.the_local_draft_could_not_be_saved_this_tab',
  },
  M10: {
    id: 'M10',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'blocked_return',
    statusKey: 'workbench.articulatory_synthesis_vtl_2_4',
    closeTitleKey: 'workbench.save_the_keyframe_edits',
    saveFailKey: 'workbench.return_to_the_keyframes_and_save_or_cancel_the',
  },
  M11: {
    id: 'M11',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'sync',
    statusKey: 'workbench.mfa_forced_alignment_of_audio_and_existing_text',
    closeTitleKey: 'workbench.save_the_mfa_settings',
    saveFailKey: 'workbench.the_mfa_settings_have_not_been_saved_wait_for',
  },
  M12: {
    id: 'M12',
    usesGlobalTransport: false,
    usesWorkspace: true,
    dirtySource: 'workspace',
    saveMode: 'async',
    alwaysCheckOnLeave: true,
    statusKey: 'workbench.annotation_alignment_independent_textgrid_and_lip_offset_saving',
    closeTitleKey: 'workbench.save_annotation_changes',
    closeBodyKey: 'workbench.the_annotations_or_lip_sync_offset_have_not_been',
    discardLabelKey: 'workbench.discard_changes_and_close',
    saveLabelKey: 'workbench.save_changes_and_close',
    saveFailKey: 'workbench.the_annotations_or_lip_sync_offset_could_not_be',
  },
  M13: {
    id: 'M13',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'sync',
    statusKey: 'workbench.chinese_to_ipa_transcription_local_character_mapping_and_offline',
    closeTitleKey: 'workbench.save_the_transcription_draft',
    closeBodyKey: 'workbench.the_text_pronunciation_choices_or_layout_have_not_been',
    saveFailKey: 'workbench.the_transcription_draft_could_not_be_saved_your_text',
  },
  M14: {
    id: 'M14',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'sync',
    statusKey: 'workbench.phonological_analysis_tables_grouping_and_three_file_export',
    closeTitleKey: 'workbench.save_the_phonological_analysis_draft',
    saveFailKey: 'workbench.the_phonological_analysis_draft_could_not_be_saved_finish',
  },
  M15: {
    id: 'M15',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'async',
    statusKey: 'workbench.perceptual_experiments_client_side_execution_and_local_recovery',
    closeTitleKey: 'workbench.save_the_experiment_and_export_the_results',
    closeBodyKey: 'workbench.settings_stimuli_and_results_are_stored_in_this_browser',
    closeExtraBodyKey: 'workbench.experiment_results_must_be_exported_to_a_file_this',
    saveFailKey: 'workbench.pause_the_experiment_save_the_project_and_export_the',
  },
  M16: {
    id: 'M16',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'before_close',
    alwaysRunBeforeClose: true,
    alwaysCheckOnLeave: true,
    allowDiscardButton: false,
    statusKey: 'workbench.recording_local_capture_and_recoverable_editing',
    serverStatusKey: 'workbench.recording_browser_capture_and_project_uploads',
    closeTitleKey: 'workbench.save_the_recording_project_and_close',
    closeBodyKey: 'workbench.closing_will_stop_recording_and_save_the_project_original',
    saveLabelKey: 'workbench.stop_save_the_project_and_close',
    saveFailKey: 'workbench.the_recording_or_project_has_not_been_saved_return',
    saveCatchKey: 'workbench.the_recording_could_not_be_saved_this_page_remains',
  },
  M17: {
    id: 'M17',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'async',
    statusKey: 'workbench.ipa_chart_plus_local_input_and_fixed_symbol_fonts',
    closeTitleKey: 'workbench.save_the_symbol_draft',
    closeBodyKey: 'workbench.the_symbol_text_or_layout_has_not_been_saved',
    saveFailKey: 'workbench.the_symbol_draft_could_not_be_saved_your_text',
    saveCatchKey: 'workbench.the_symbol_draft_could_not_be_saved',
  },
  M18: {
    id: 'M18',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'none',
    saveMode: 'none',
    statusKey: 'workbench.phonetics_paper_reader_distributed_papers_and_local_reading',
    closeTitleKey: 'workbench.save_the_parameter_draft',
    saveFailKey: 'workbench.the_local_draft_could_not_be_saved_this_tab',
  },
  M19: {
    id: 'M19',
    usesGlobalTransport: false,
    usesWorkspace: false,
    dirtySource: 'ref',
    saveMode: 'async',
    statusKey: 'workbench.language_maps_feature_distributions_and_local_research_projects',
    closeTitleKey: 'workbench.save_the_map_project',
    saveFailKey: 'workbench.the_map_project_has_not_been_saved_retry_or',
  },
};

export const LEAVE_PROJECT_ORDER: readonly (ModuleId | 'settings')[] = [
  'M16', 'M17', 'settings', 'M01', 'M02', 'M03', 'M04', 'M05', 'M06', 'M07',
  'M08', 'M09', 'M10', 'M11', 'M12', 'M13', 'M14', 'M15', 'M18', 'M19',
];

export interface CloseModalCopy {
  title: string;
  body: string;
  extraBody?: string;
  showDiscard: boolean;
  discardLabel: string;
  saveLabel: string;
}

export function closeModalCopy(
  id: string,
  m06Pending: boolean,
  moduleTitle: string,
): CloseModalCopy {
  if (id === 'settings') {
    return {
      title: tr('workbench.apply_font_settings'),
      body: tr('workbench.font_edits_have_not_been_applied_apply_them_and'),
      showDiscard: true,
      discardLabel: tr('workbench.discard_font_edits_and_close'),
      saveLabel: tr('workbench.apply_fonts_and_close'),
    };
  }
  const desc = isModuleId(id) ? MODULE_DESCRIPTORS[id] : undefined;
  if (id === 'M06' && m06Pending) {
    return {
      title: tr(desc!.closeTitleKey),
      body: tr('workbench.synthesized_results_have_not_been_saved_saving_first_retries'),
      showDiscard: true,
      discardLabel: tr('workbench.discard_results_and_draft_then_close'),
      saveLabel: tr('workbench.save_results_and_draft_then_close'),
    };
  }
  return {
    title: tr(desc?.closeTitleKey ?? 'workbench.save_the_parameter_draft'),
    body: desc?.closeBodyKey ? tr(desc.closeBodyKey) : tr('workbench.unsavedModuleDraft', {title: moduleTitle}),
    extraBody: desc?.closeExtraBodyKey ? tr(desc.closeExtraBodyKey) : undefined,
    showDiscard: desc?.allowDiscardButton !== false,
    discardLabel: tr(desc?.discardLabelKey ?? 'workbench.discard_draft_and_close'),
    saveLabel: tr(desc?.saveLabelKey ?? 'workbench.save_draft_and_close'),
  };
}

export function statusBarText(id: string | undefined, serverMode: boolean): string {
  if (!id) return tr('workbench.ready_choose_a_tool_to_begin');
  if (!isModuleId(id)) return tr('workbench.ready_choose_a_file_to_begin');
  const desc = MODULE_DESCRIPTORS[id];
  return tr(serverMode && desc.serverStatusKey ? desc.serverStatusKey : desc.statusKey);
}

export function storageStatusText(active: string, hasResearch: boolean): string {
  if (hasResearch && active === 'M18') return tr('workbench.papers_and_annotations_are_saved_in_the_current_workspace');
  if (hasResearch && active !== 'M17') return tr('workbench.project_resources_for_the_current_account');
  return tr('workbench.local_files_no_automatic_upload');
}

export function navGroupsForSidebar(
  allGroups: readonly string[],
  allModules: readonly Module[],
  visibleModules: readonly Module[],
  collapsed: boolean,
) {
  const source = collapsed ? allModules : visibleModules;
  return allGroups
    .map((group, index) => ({group, index, items: source.filter(m => m.group === index)}))
    .filter(entry => entry.items.length > 0);
}

export interface ModuleSaveHost {
  isDirty(id: string): boolean;
  saveM01(): boolean;
  m01DrawerOpen(): boolean;
  saveFallbackDraft(id: string): boolean;
  savePage(id: ModuleId | 'settings'): boolean | Promise<boolean> | undefined;
  beforeClosePage(id: 'M16'): Promise<boolean> | undefined;
  hasMountedPage(id: ModuleId | 'settings'): boolean;
  cancelClose(): void;
  setNotice(value: string | MessageDescriptor): void;
}

export async function runModuleSaveOnClose(id: string, host: ModuleSaveHost): Promise<boolean> {
  if (id === 'settings') {
    try {
      const ok = await host.savePage('settings');
      if (!ok) host.setNotice(message('workbench.the_font_settings_could_not_be_applied_your_settings'));
      return !!ok;
    } catch (error) {
      host.setNotice(error instanceof Error ? uiErrorMessage(error) : message('workbench.the_font_settings_could_not_be_applied_your_settings'));
      return false;
    }
  }
  if (!isModuleId(id)) {
    const ok = host.saveFallbackDraft(id);
    if (!ok) host.setNotice(message('workbench.the_local_draft_could_not_be_saved_this_tab'));
    return ok;
  }
  const desc = MODULE_DESCRIPTORS[id];
  if (desc.saveMode === 'return_to_tool') {
    host.cancelClose();
    return false;
  }
  if (desc.saveMode === 'blocked_return') {
    host.setNotice(message(desc.saveFailKey));
    return false;
  }
  if (desc.saveMode === 'm01') {
    if (host.m01DrawerOpen()) {
      host.setNotice(message('workbench.apply_or_cancel_the_edits_in_the_parameter_settings'));
      return false;
    }
    const ok = host.saveM01();
    if (!ok) host.setNotice(message(desc.saveFailKey));
    return ok;
  }
  if (desc.saveMode === 'before_close') {
    try {
      const ok = (!host.hasMountedPage('M16') && !host.isDirty('M16')) || !!(await host.beforeClosePage('M16'));
      if (!ok) host.setNotice(message(desc.saveFailKey));
      return ok;
    } catch (error) {
      host.setNotice(error instanceof Error ? uiErrorMessage(error) : message(desc.saveCatchKey ?? desc.saveFailKey));
      return false;
    }
  }
  if (desc.saveMode === 'none') return true;
  try {
    const ok = await host.savePage(id);
    if (!ok) host.setNotice(message(desc.saveFailKey));
    return !!ok;
  } catch (error) {
    host.setNotice(error instanceof Error ? uiErrorMessage(error) : message(desc.saveCatchKey ?? desc.saveFailKey));
    return false;
  }
}

export async function saveAllModulesBeforeLeave(host: ModuleSaveHost): Promise<boolean> {
  for (const id of LEAVE_PROJECT_ORDER) {
    if (id === 'M16') {
      if (host.hasMountedPage('M16')) {
        try {
          if (!(await host.beforeClosePage('M16'))) return false;
        } catch {
          return false;
        }
      }
      continue;
    }
    if (id === 'M12') {
      if (host.hasMountedPage('M12')) {
        try {
          if (!(await host.savePage('M12'))) return false;
        } catch {
          return false;
        }
      }
      continue;
    }
    if (id === 'settings') {
      if (host.isDirty('settings')) {
        try {
          if (!(await host.savePage('settings'))) return false;
        } catch {
          return false;
        }
      }
      continue;
    }
    const desc = MODULE_DESCRIPTORS[id];
    if (desc.saveMode === 'none' || !host.isDirty(id)) continue;
    if (desc.saveMode === 'm01') {
      if (host.m01DrawerOpen()) {
        host.setNotice(message('workbench.apply_or_cancel_the_edits_in_the_parameter_settings'));
        return false;
      }
      if (!host.saveM01()) return false;
      continue;
    }
    if (desc.saveMode === 'blocked_return') {
      host.setNotice(message(desc.saveFailKey));
      return false;
    }
    try {
      if (!(await host.savePage(id))) return false;
    } catch {
      return false;
    }
  }
  return true;
}
