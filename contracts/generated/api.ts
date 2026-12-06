/** Generated from contracts/openapi.json. Do not edit. */
export interface paths {
    "/api/v1/assets": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Listing */
        get: operations["list_assets"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Metadata */
        get: operations["get_asset"];
        put?: never;
        post?: never;
        /** Delete */
        delete: operations["delete_asset"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/content": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Download */
        get: operations["download_asset"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/delete-impact": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Impact */
        get: operations["get_delete_impact"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/egg-preview": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Egg Open */
        post: operations["open_asset_egg_preview"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/egg-preview/{session_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Egg Update */
        post: operations["update_asset_egg_preview"];
        /** Egg Close */
        delete: operations["close_asset_egg_preview"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/parameters": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Parameters */
        get: operations["asset_parameter_table"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/recording-preview": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Recording Spectrum */
        get: operations["recording_spectrogram_preview"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/spectrogram": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Spectrogram */
        get: operations["asset_spectrogram_preview"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/assets/{asset_id}/textgrid": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Textgrid */
        get: operations["preview_textgrid"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/challenge": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Challenge */
        get: operations["get_login_challenge"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/forgot-password": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Forgot */
        post: operations["request_password_recovery"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/login": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Login */
        post: operations["login_account"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/logout": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Logout */
        post: operations["logout_account"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/me": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Me */
        get: operations["get_current_account"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/options": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Options */
        get: operations["public_account_options"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/register": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Register */
        post: operations["request_registration"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/reset-password": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Reset */
        post: operations["reset_password"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/verify-email": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Verify */
        post: operations["verify_registration"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/capabilities": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Capabilities */
        get: operations["get_capabilities"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/conversations": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Admin Conversations */
        get: operations["admin_conversations_api_v1_feedback_admin_conversations_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/conversations/{owner}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Admin Conversation */
        get: operations["admin_conversation_api_v1_feedback_admin_conversations__owner__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/conversations/{owner}/messages": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Admin Send */
        post: operations["admin_send_api_v1_feedback_admin_conversations__owner__messages_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/conversations/{owner}/read": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Admin Read */
        post: operations["admin_read_api_v1_feedback_admin_conversations__owner__read_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/conversations/{owner}/restore": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Restore */
        post: operations["restore_api_v1_feedback_admin_conversations__owner__restore_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/conversations/{owner}/status": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Status */
        post: operations["status_api_v1_feedback_admin_conversations__owner__status_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/conversations/{owner}/trash": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Trash */
        post: operations["trash_api_v1_feedback_admin_conversations__owner__trash_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/devices": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Devices */
        get: operations["devices_api_v1_feedback_admin_devices_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/devices/pairing": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Pairing */
        post: operations["pairing_api_v1_feedback_admin_devices_pairing_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/devices/pairing/complete": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Pair Complete */
        post: operations["pair_complete_api_v1_feedback_admin_devices_pairing_complete_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/devices/{device_id}/revoke": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Revoke */
        post: operations["revoke_api_v1_feedback_admin_devices__device_id__revoke_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/events": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Stream */
        get: operations["stream_api_v1_feedback_admin_events_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/mail/{mid}/retry": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Retry */
        post: operations["retry_api_v1_feedback_admin_mail__mid__retry_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/web/decision": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Web Decision */
        post: operations["web_decision_api_v1_feedback_admin_web_decision_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/web/quota": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Web Quota */
        post: operations["web_quota_api_v1_feedback_admin_web_quota_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/web/requests": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Web Requests */
        get: operations["web_requests_api_v1_feedback_admin_web_requests_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/admin/web/status": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Web Status */
        get: operations["web_status_api_v1_feedback_admin_web_status_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/conversation": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Conversation */
        get: operations["conversation_api_v1_feedback_conversation_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Health */
        get: operations["health_api_v1_feedback_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/identity": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Device Start */
        post: operations["device_start_api_v1_feedback_identity_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/internal/web-operation": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Account Feedback */
        post: operations["account_feedback_api_v1_feedback_internal_web_operation_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/messages": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Send */
        post: operations["send_api_v1_feedback_messages_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/preferences": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Preferences */
        post: operations["preferences_api_v1_feedback_preferences_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/read": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Read */
        post: operations["read_api_v1_feedback_read_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/unread": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Unread */
        get: operations["unread_api_v1_feedback_unread_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/verification": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Start */
        post: operations["start_api_v1_feedback_verification_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/feedback/verification/complete": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Complete */
        post: operations["complete_api_v1_feedback_verification_complete_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Health */
        get: operations["get_health"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Listing */
        get: operations["list_jobs"];
        put?: never;
        /** Create */
        post: operations["create_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/batches/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create Batch */
        post: operations["create_acoustic_batch"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/batches/list": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** List Batches */
        get: operations["list_acoustic_batches"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/batches/{batch_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Get Batch */
        get: operations["get_acoustic_batch"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/batches/{batch_id}/cancel": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Cancel Batch */
        post: operations["cancel_acoustic_batch"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/egg/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Egg */
        post: operations["create_egg_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/egg/fonts": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Egg Fonts */
        post: operations["check_egg_export_fonts"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-inputs": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Local Input */
        post: operations["register_local_acoustic_input"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-inputs/stream": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Stream Input */
        post: operations["stream_local_acoustic_input"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-lip-conversion": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Convert Lip */
        post: operations["convert_local_legacy_lip"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-parameter-window": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Parameter Window */
        post: operations["read_local_parameter_window"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-results/{asset_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Local Result */
        get: operations["read_local_acoustic_result"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-storage": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Status */
        get: operations["local_storage_status"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-storage/cleanup": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Cleanup */
        post: operations["clean_expired_local_results"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-storage/clear-all": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Clear All */
        post: operations["clear_all_local_result_caches"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-storage/export-receipt": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Exported */
        post: operations["acknowledge_local_export"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/local-storage/policy": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Policy */
        post: operations["configure_local_retention"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/lpc/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Lpc */
        post: operations["create_lpc_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/lpc/fonts": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Lpc Fonts */
        post: operations["check_lpc_export_fonts"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m05/catalog": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** M05 Catalog */
        get: operations["lip_catalog"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m05/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M05 Create */
        post: operations["create_lip_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m05/uploads": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M05 Begin */
        post: operations["begin_local_lip_video"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m05/uploads/{key}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        /** M05 Block */
        put: operations["write_local_lip_video"];
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m05/uploads/{key}/abort": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M05 Abort */
        post: operations["abort_local_lip_video"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m05/uploads/{key}/finalize": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M05 Finish */
        post: operations["finalize_local_lip_video"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m05/{key}/repeat": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M05 Repeat */
        post: operations["render_lip_animation"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m06/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create M06 */
        post: operations["create_speech_synthesis_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m07/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create M07 */
        post: operations["create_phonation_synthesis_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m08/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M08 */
        post: operations["create_m08_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m08/history": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M08 History */
        post: operations["m08_history"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m08/list/{project_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** M08 List */
        get: operations["list_m08_results"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m08/remove": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M08 Remove */
        post: operations["remove_m08_results"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m08/rename": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M08 Rename */
        post: operations["rename_m08_results"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m08/save": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M08 Save */
        post: operations["save_m08_result"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m11/catalog": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** M11 Catalog */
        get: operations["mfa_component_catalog"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m11/component": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Component */
        post: operations["manage_local_mfa_component"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m11/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** M11 Create */
        post: operations["create_mfa_alignment_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m14/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create M14 */
        post: operations["create_phonology_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m16/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create Recording */
        post: operations["create_recording_processing_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m16/live-preview": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Recording Live */
        post: operations["recording_live_spectrogram"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/m16/project": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Read Recording Project */
        get: operations["read_recording_project"];
        put?: never;
        /** Save Recording Project */
        post: operations["save_recording_project"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/parents/latest": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Parent */
        get: operations["find_acoustic_parent"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/spec2wav/create": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Reconstruct */
        post: operations["create_spec2wav_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/spec2wav/preview": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Spec2Wav Preview */
        post: operations["preview_spec2wav_source"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/spec2wav/vocoder": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Status */
        get: operations["local_vocoder_status"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/spec2wav/vocoder/download": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Download */
        post: operations["download_local_vocoder"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/{job_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Get */
        get: operations["get_job"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/{job_id}/cancel": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Cancel */
        post: operations["cancel_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/{job_id}/events": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Events */
        get: operations["get_job_events"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/jobs/{job_id}/retry": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Retry */
        post: operations["retry_job"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/papers/{project_id}/request": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Request Paper */
        post: operations["paper_request"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/preferences": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Listing */
        get: operations["get_account_preferences"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/preferences/{module}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        /** Patch */
        patch: operations["patch_account_preferences"];
        trace?: never;
    };
    "/api/v1/preview/egg": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Egg Open */
        post: operations["open_local_egg_preview"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/preview/egg/{session_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Egg Update */
        post: operations["update_local_egg_preview"];
        /** Egg Close */
        delete: operations["close_local_egg_preview"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/preview/parameters": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Parameters */
        post: operations["local_parameter_table"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/preview/spectrogram": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Spectrogram */
        post: operations["local_spectrogram_preview"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/projects": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Listing */
        get: operations["list_projects"];
        put?: never;
        /** Create */
        post: operations["create_project"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/projects/{project_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Get */
        get: operations["get_project"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        /** Rename */
        patch: operations["rename_project"];
        trace?: never;
    };
    "/api/v1/storage/usage": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Usage */
        get: operations["get_storage_usage"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/uploads": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create */
        post: operations["create_upload"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/uploads/{asset_id}/blocks": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        /** Append */
        put: operations["append_upload_block"];
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/uploads/{asset_id}/finalize": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Finalize */
        post: operations["finalize_upload"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/vocal/sessions": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Open Session */
        post: operations["open_vocal_session"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/vocal/sessions/{session_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Invoke */
        post: operations["invoke_vocal_session"];
        /** Close */
        delete: operations["close_vocal_session"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/web-feedback": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Operation */
        post: operations["account_feedback_operation"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/workspaces/capacity-request": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Capacity Status */
        get: operations["get_web_capacity_request"];
        put?: never;
        /** Capacity */
        post: operations["request_web_capacity"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/workspaces/default-project": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Default Project */
        post: operations["open_default_web_project"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/workspaces/heartbeat": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Heartbeat */
        post: operations["heartbeat_web_workspace"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/workspaces/open": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Open Workspace */
        post: operations["open_web_workspace"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/workspaces/presence": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Online */
        get: operations["get_web_presence"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/workspaces/server-load": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Server Load */
        get: operations["get_web_server_load"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
}
export type webhooks = Record<string, never>;
export interface components {
    schemas: {
        /** AccountFeedbackInput */
        AccountFeedbackInput: {
            /** Args */
            args?: {
                [key: string]: unknown;
            };
            /** Email */
            email: string;
            /**
             * Operation
             * @enum {string}
             */
            operation: "status" | "health" | "unread" | "messages" | "send" | "read" | "setMailNotifications";
        };
        /** AcousticAssetRef */
        AcousticAssetRef: {
            /** Asset Id */
            asset_id: string;
            /** Sha256 */
            sha256: string;
        };
        /** AcousticBackendObservation */
        AcousticBackendObservation: {
            /**
             * Actual
             * @enum {string}
             */
            actual: "native_reaper" | "reaper_python" | "irapt1" | "praat_fallback" | "unavailable" | "disabled" | "swift-f0/0.3.0";
            /**
             * Details
             * @default null
             */
            details: {
                [key: string]: unknown;
            } | null;
            /**
             * Reason
             * @default null
             */
            reason: string | null;
            /**
             * Resource Sha256
             * @default null
             */
            resource_sha256: string | null;
            /**
             * Stage
             * @enum {string}
             */
            stage: "reaper" | "wm_f0" | "swift";
        };
        /** AcousticBackendPolicy */
        AcousticBackendPolicy: {
            /**
             * Reaper
             * @default native_then_python
             * @enum {string}
             */
            reaper: "native_required" | "native_then_python" | "python_only" | "disabled";
            /**
             * Wm F0
             * @default irapt_then_praat
             * @constant
             */
            wm_f0: "irapt_then_praat";
        };
        /** AcousticBatchCounts */
        AcousticBatchCounts: {
            /** Cancel Requested */
            cancel_requested: number;
            /** Cancelled */
            cancelled: number;
            /** Failed */
            failed: number;
            /** Interrupted */
            interrupted: number;
            /** Not Started */
            not_started: number;
            /** Queued */
            queued: number;
            /** Running */
            running: number;
            /** Succeeded */
            succeeded: number;
        };
        /** AcousticBatchItem */
        AcousticBatchItem: {
            /** Audio Asset Id */
            audio_asset_id: string;
            /**
             * Error Code
             * @default null
             */
            error_code: string | null;
            /** Index */
            index: number;
            /** Job Id */
            job_id: string | null;
            /**
             * Progress
             * @default 0
             */
            progress: number;
            /**
             * State
             * @enum {string}
             */
            state: "not_started" | "queued" | "running" | "cancel_requested" | "succeeded" | "failed" | "cancelled" | "interrupted";
        };
        /** AcousticBatchSummary */
        AcousticBatchSummary: {
            /** Batch Id */
            batch_id: string;
            /** Closed */
            closed: boolean;
            /**
             * Complete
             * @description True only when the closed batch succeeded for every requested file
             */
            complete: boolean;
            counts: components["schemas"]["AcousticBatchCounts"];
            /** Items */
            items: components["schemas"]["AcousticBatchItem"][];
            /**
             * Kind
             * @default acoustic_batch
             * @constant
             */
            kind: "acoustic_batch";
            /**
             * Schema Version
             * @default m01/1
             * @constant
             */
            schema_version: "m01/1";
            /** Total */
            total: number;
        };
        /**
         * AcousticBundleFile
         * @description M01's versioned file budget does not widen M03/M04 manifests.
         */
        AcousticBundleFile: {
            /** Expires At */
            expires_at: number | null;
            /** Id */
            id: string;
            /**
             * Kind
             * @default result
             * @constant
             */
            kind: "result";
            /** Name */
            name: string;
            /** Sha256 */
            sha256: string;
            /** Size Bytes */
            size_bytes: number;
        };
        /** AcousticConfigSnapshot */
        AcousticConfigSnapshot: {
            backend_policy?: components["schemas"]["AcousticBackendPolicy"];
            /** @default null */
            extended: components["schemas"]["AcousticExtended"] | null;
            selection?: components["schemas"]["AcousticSelection"];
            settings?: components["schemas"]["AcousticSettings"];
        };
        /** AcousticDecodedAudio */
        AcousticDecodedAudio: {
            /** Channels */
            channels: number;
            /**
             * Sample Count
             * @description Frames per channel, never the flattened channel sample count
             */
            sample_count: number;
            /**
             * Sample Dtype
             * @enum {string}
             */
            sample_dtype: "uint8" | "int16" | "int32" | "float32" | "float64";
            /** Sample Rate Hz */
            sample_rate_hz: number;
        };
        /** AcousticExtended */
        AcousticExtended: {
            /**
             * Audio Channel
             * @default null
             */
            audio_channel: number | null;
            /** Channel Overrides */
            channel_overrides?: {
                [key: string]: number;
            };
            /** @default null */
            egg: components["schemas"]["JointEggSettings"] | null;
            /**
             * Max Duration S
             * @default 1800
             * @constant
             */
            max_duration_s: 1800;
            /** Preprocessing */
            preprocessing?: {
                [key: string]: {
                    [key: string]: unknown;
                };
            };
            /**
             * Revision
             * @default bounded/1
             * @constant
             */
            revision: "bounded/1";
        };
        /** AcousticFileManifest */
        AcousticFileManifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Completed At */
            completed_at: number;
            /** Expires At */
            expires_at: number | null;
            /** Files */
            files: components["schemas"]["AcousticResultFile"][];
            /** Job Id */
            job_id: string;
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "acoustic_file";
            metadata: components["schemas"]["AcousticMetadata"];
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
            /**
             * Retention
             * @enum {string}
             */
            retention: "server" | "local";
            /** Row Count */
            row_count: number;
            /**
             * Schema Version
             * @default m01/1
             * @constant
             */
            schema_version: "m01/1";
        };
        /** AcousticInputSnapshot */
        AcousticInputSnapshot: {
            /** Asset Id */
            asset_id: string;
            /** Expires At */
            expires_at: number | null;
            /**
             * Role
             * @enum {string}
             */
            role: "audio" | "textgrid" | "lip";
            /** Sha256 */
            sha256: string;
        };
        /** AcousticInputs */
        AcousticInputs: {
            audio: components["schemas"]["AcousticAssetRef"];
            /** @default null */
            lip: components["schemas"]["AcousticAssetRef"] | null;
            /** @default null */
            textgrid: components["schemas"]["AcousticAssetRef"] | null;
        };
        /** AcousticManagedFile */
        AcousticManagedFile: {
            /** Expires At */
            expires_at: number | null;
            /** Id */
            id: string;
            /**
             * Kind
             * @default result
             * @constant
             */
            kind: "result";
            /** Name */
            name: string;
            /** Sha256 */
            sha256: string;
            /** Size Bytes */
            size_bytes: number;
        };
        /** AcousticMetadata */
        AcousticMetadata: {
            /**
             * Adapter Version
             * @default m01-adapter/1
             * @constant
             */
            adapter_version: "m01-adapter/1";
            /**
             * Algorithm Id
             * @default m01.parameter_estimation
             * @constant
             */
            algorithm_id: "m01.parameter_estimation";
            /**
             * Algorithm Version
             * @default legacy-numeric/1
             * @enum {string}
             */
            algorithm_version: "legacy-numeric/1" | "reviewed-numeric/1" | "reviewed-numeric/2";
            /** Backends */
            backends: components["schemas"]["AcousticBackendObservation"][];
            /**
             * Computation Revision
             * @default acoustic/1
             * @enum {string}
             */
            computation_revision: "acoustic/1" | "acoustic/2" | "acoustic/3" | "acoustic/4";
            config: components["schemas"]["AcousticConfigSnapshot"];
            /** Config Sha256 */
            config_sha256: string;
            /** Core Version */
            core_version: string;
            decoded: components["schemas"]["AcousticDecodedAudio"];
            /** Inputs */
            inputs: components["schemas"]["AcousticInputSnapshot"][];
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m01/1
             * @constant
             */
            schema_version: "m01/1";
            /** Source Ids */
            source_ids: string[];
        };
        /** AcousticNumericColumn */
        AcousticNumericColumn: {
            /**
             * Key
             * @enum {string}
             */
            key: "pF0" | "rF0" | "pF1" | "pF2" | "pF3" | "pF4" | "pB1" | "pB2" | "pB3" | "pB4" | "H1_pF0" | "H1_rF0" | "H2_pF0" | "H2_rF0" | "H4_pF0" | "H4_rF0" | "A1_pF0" | "A1_rF0" | "A2_pF0" | "A2_rF0" | "A3_pF0" | "A3_rF0" | "H1H2u_pF0" | "H1H2u_rF0" | "H2H4u_pF0" | "H2H4u_rF0" | "H1A1u_pF0" | "H1A1u_rF0" | "H1A2u_pF0" | "H1A2u_rF0" | "H1A3u_pF0" | "H1A3u_rF0" | "H1A1c_pF0" | "H1A1c_rF0" | "H1A2c_pF0" | "H1A2c_rF0" | "H1A3c_pF0" | "H1A3c_rF0" | "H1H2c_pF0" | "H1H2c_rF0" | "H2H4c_pF0" | "H2H4c_rF0" | "H2K_pF0" | "H2K_rF0" | "H5K_pF0" | "H5K_rF0" | "H42Ku_pF0" | "H42Ku_rF0" | "H2KH5Ku_pF0" | "H2KH5Ku_rF0" | "H42Kc_pF0" | "H42Kc_rF0" | "H2KH5Kc_pF0" | "H2KH5Kc_rF0" | "CPP_pF0" | "CPP_rF0" | "Intensity" | "HNR05_pF0" | "HNR15_pF0" | "HNR25_pF0" | "HNR35_pF0" | "HNR05_rF0" | "HNR15_rF0" | "HNR25_rF0" | "HNR35_rF0" | "SHR_pF0" | "SHR_rF0" | "SpectralSlope_pF0" | "SpectralSlope_rF0" | "Jitter_Local" | "Jitter_RAP" | "Jitter_PPQ5" | "Shimmer_Local" | "Shimmer_APQ3" | "Shimmer_APQ5" | "Shimmer_APQ11" | "LipArea" | "LipWidth" | "LipOpen" | "LipCirc" | "sF0" | "H1_sF0" | "H2_sF0" | "H4_sF0" | "A1_sF0" | "A2_sF0" | "A3_sF0" | "H1H2u_sF0" | "H2H4u_sF0" | "H1A1u_sF0" | "H1A2u_sF0" | "H1A3u_sF0" | "H1A1c_sF0" | "H1A2c_sF0" | "H1A3c_sF0" | "H1H2c_sF0" | "H2H4c_sF0" | "H2K_sF0" | "H5K_sF0" | "H42Ku_sF0" | "H2KH5Ku_sF0" | "H42Kc_sF0" | "H2KH5Kc_sF0" | "CPP_sF0" | "HNR05_sF0" | "HNR15_sF0" | "HNR25_sF0" | "HNR35_sF0" | "SHR_sF0" | "SpectralSlope_sF0" | "SOE_pF0" | "SOE_rF0";
            /** Label */
            label: string;
            /**
             * Nonfinite
             * @description 0 finite; 1 NaN; 2 +Infinity; 3 -Infinity
             */
            nonfinite: (0 | 1 | 2 | 3)[];
            /**
             * Reason
             * @description Unknown cause is explicit. No inferred unvoiced/failed label from a legacy NaN.
             */
            reason: ("legacy_nonfinite_unknown" | null)[];
            /**
             * Scope
             * @enum {string}
             */
            scope: "catalog" | "legacy_service_extension";
            /** Unit */
            unit: string;
            /** Values */
            values: (number | null)[];
        };
        /** AcousticRequest */
        AcousticRequest: {
            config?: components["schemas"]["AcousticConfigSnapshot"];
            /** Idempotency Key */
            idempotency_key: string;
            inputs: components["schemas"]["AcousticInputs"];
            /**
             * Operation
             * @default acoustic_analysis
             * @constant
             */
            operation: "acoustic_analysis";
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m01/1
             * @constant
             */
            schema_version: "m01/1";
        };
        /** AcousticResult */
        AcousticResult: {
            /** Column Order */
            column_order: string[];
            metadata: components["schemas"]["AcousticMetadata"];
            /** Numeric */
            numeric: components["schemas"]["AcousticNumericColumn"][];
            /**
             * Schema Version
             * @default m01/1
             * @constant
             */
            schema_version: "m01/1";
            /** Text */
            text: components["schemas"]["AcousticTextColumn"][];
            /** Times S */
            times_s: number[];
        };
        /** AcousticResultFile */
        AcousticResultFile: {
            /** Asset Id */
            asset_id: string;
            /** Expires At */
            expires_at: number | null;
            /**
             * Format
             * @enum {string}
             */
            format: "xlsx" | "sqlite";
            /** Sha256 */
            sha256: string;
            /** Size Bytes */
            size_bytes: number;
        };
        /** AcousticSelection */
        AcousticSelection: {
            /** Keys */
            keys?: ("pF0" | "rF0" | "pF1" | "pF2" | "pF3" | "pF4" | "pB1" | "pB2" | "pB3" | "pB4" | "H1_pF0" | "H1_rF0" | "H2_pF0" | "H2_rF0" | "H4_pF0" | "H4_rF0" | "A1_pF0" | "A1_rF0" | "A2_pF0" | "A2_rF0" | "A3_pF0" | "A3_rF0" | "H1H2u_pF0" | "H1H2u_rF0" | "H2H4u_pF0" | "H2H4u_rF0" | "H1A1u_pF0" | "H1A1u_rF0" | "H1A2u_pF0" | "H1A2u_rF0" | "H1A3u_pF0" | "H1A3u_rF0" | "H1A1c_pF0" | "H1A1c_rF0" | "H1A2c_pF0" | "H1A2c_rF0" | "H1A3c_pF0" | "H1A3c_rF0" | "H1H2c_pF0" | "H1H2c_rF0" | "H2H4c_pF0" | "H2H4c_rF0" | "H2K_pF0" | "H2K_rF0" | "H5K_pF0" | "H5K_rF0" | "H42Ku_pF0" | "H42Ku_rF0" | "H2KH5Ku_pF0" | "H2KH5Ku_rF0" | "H42Kc_pF0" | "H42Kc_rF0" | "H2KH5Kc_pF0" | "H2KH5Kc_rF0" | "CPP_pF0" | "CPP_rF0" | "Intensity" | "HNR05_pF0" | "HNR15_pF0" | "HNR25_pF0" | "HNR35_pF0" | "HNR05_rF0" | "HNR15_rF0" | "HNR25_rF0" | "HNR35_rF0" | "SHR_pF0" | "SHR_rF0" | "SpectralSlope_pF0" | "SpectralSlope_rF0" | "Jitter_Local" | "Jitter_RAP" | "Jitter_PPQ5" | "Shimmer_Local" | "Shimmer_APQ3" | "Shimmer_APQ5" | "Shimmer_APQ11" | "LipArea" | "LipWidth" | "LipOpen" | "LipCirc" | "sF0" | "H1_sF0" | "H2_sF0" | "H4_sF0" | "A1_sF0" | "A2_sF0" | "A3_sF0" | "H1H2u_sF0" | "H2H4u_sF0" | "H1A1u_sF0" | "H1A2u_sF0" | "H1A3u_sF0" | "H1A1c_sF0" | "H1A2c_sF0" | "H1A3c_sF0" | "H1H2c_sF0" | "H2H4c_sF0" | "H2K_sF0" | "H5K_sF0" | "H42Ku_sF0" | "H2KH5Ku_sF0" | "H42Kc_sF0" | "H2KH5Kc_sF0" | "CPP_sF0" | "HNR05_sF0" | "HNR15_sF0" | "HNR25_sF0" | "HNR35_sF0" | "SHR_sF0" | "SpectralSlope_sF0")[];
            /**
             * Mode
             * @default catalog
             * @enum {string}
             */
            mode: "catalog" | "legacy_service";
        };
        /** AcousticSettings */
        AcousticSettings: {
            /**
             * Energy Window Ms
             * @default 40
             */
            energy_window_ms: number;
            /**
             * Frameshift Ms
             * @default 5
             */
            frameshift_ms: number;
            /**
             * Lip Smooth Win Size
             * @default 0
             */
            lip_smooth_win_size: number;
            /**
             * Max F0
             * @default 800
             */
            max_f0: number;
            /**
             * Max Formant
             * @default 6000
             */
            max_formant: number;
            /**
             * Min F0
             * @default 30
             */
            min_f0: number;
            /**
             * N Periods
             * @default 3
             */
            n_periods: number;
            /**
             * Num Formants
             * @default 5
             */
            num_formants: number;
            /**
             * Only Voiced
             * @default true
             */
            only_voiced: boolean;
            /**
             * Reaper Hilbert
             * @default true
             */
            reaper_hilbert: boolean;
            /**
             * Reaper No Highpass
             * @default false
             */
            reaper_no_highpass: boolean;
            /**
             * Silence Threshold
             * @default 0.03
             */
            silence_threshold: number;
            /**
             * Smooth Win Size
             * @default 10
             */
            smooth_win_size: number;
            /**
             * Windowsize Ms
             * @default 40
             */
            windowsize_ms: number;
        };
        /** AcousticTaskManifest */
        AcousticTaskManifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticBundleFile"][];
            /**
             * Format Revision
             * @default legacy/1
             * @enum {string}
             */
            format_revision: "legacy/1" | "m01-bundle/2";
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_acoustic_files";
            /**
             * Operation
             * @enum {string}
             */
            operation: "acoustic_analysis" | "textgrid_segment";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** AcousticTextColumn */
        AcousticTextColumn: {
            /** Key */
            key: string;
            /** Values */
            values: string[];
        };
        /** AssetList */
        AssetList: {
            /** Assets */
            assets: components["schemas"]["AssetView"][];
        };
        /** AssetView */
        AssetView: {
            /** Created At */
            created_at: number;
            /** Error Code */
            error_code: string | null;
            /** Expected Bytes */
            expected_bytes: number | null;
            /** Expires At */
            expires_at: number;
            /** Id */
            id: string;
            /**
             * Kind
             * @enum {string}
             */
            kind: "input" | "result" | "archive" | "temporary";
            /** Name */
            name: string;
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
            /** Project Id */
            project_id: string;
            /** Reserved Bytes */
            reserved_bytes: number;
            /** Sha256 */
            sha256: string | null;
            /** Size Bytes */
            size_bytes: number;
            /**
             * State
             * @enum {string}
             */
            state: "uploading" | "ready" | "deleting" | "delete_failed" | "deleted";
        };
        /** Audio */
        Audio: {
            /** Channel Roles */
            channel_roles: string[];
            /** Channels */
            channels: number;
            /**
             * Origin
             * @enum {string}
             */
            origin: "file" | "recording" | "generated";
            /** Sample Count */
            sample_count: number;
            /** Sample Rate Hz */
            sample_rate_hz: number;
        };
        /** BatchInputs */
        BatchInputs: {
            audio: components["schemas"]["AcousticAssetRef"];
            legacy_result?: components["schemas"]["AcousticAssetRef"] | null;
            lip?: components["schemas"]["AcousticAssetRef"] | null;
            parent_result?: components["schemas"]["AcousticAssetRef"] | null;
            textgrid?: components["schemas"]["AcousticAssetRef"] | null;
        };
        /** BatchList */
        BatchList: {
            /** Batches */
            batches: components["schemas"]["BatchView"][];
        };
        /** BatchRequest */
        BatchRequest: {
            config?: components["schemas"]["AcousticConfigSnapshot"] | null;
            /** Idempotency Key */
            idempotency_key: string;
            /** Inputs */
            inputs: components["schemas"]["BatchInputs"][];
            /** Layer */
            layer?: string | null;
            /**
             * Operation
             * @enum {string}
             */
            operation: "acoustic_analysis" | "textgrid_segment";
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m01-batch/1
             * @constant
             */
            schema_version: "m01-batch/1";
        };
        /** BatchView */
        BatchView: {
            /** Audio Names */
            audio_names: string[];
            /** Cancel Requested */
            cancel_requested: boolean;
            /** Created At */
            created_at: number;
            /** Id */
            id: string;
            /**
             * Operation
             * @enum {string}
             */
            operation: "acoustic_analysis" | "textgrid_segment";
            /** Project Id */
            project_id: string;
            /** Request Sha256 */
            request_sha256: string;
            summary: components["schemas"]["AcousticBatchSummary"];
            /** Updated At */
            updated_at: number;
        };
        /** Capabilities */
        Capabilities: {
            /** Algorithms */
            algorithms: string[];
            /**
             * Api Version
             * @default 1.1.0
             */
            api_version: string;
            /** Limitations */
            limitations: string[];
            /**
             * Stage
             * @default P02
             * @enum {string}
             */
            stage: "P02" | "P05" | "P06" | "P07";
            /**
             * Storage Operations
             * @default []
             */
            storage_operations: string[];
            /**
             * Task Operations
             * @default []
             */
            task_operations: string[];
        };
        /** CapacityRequest */
        CapacityRequest: {
            /**
             * Duration
             * @default today
             * @enum {string}
             */
            duration: "today" | "7d" | "30d";
            /** Reason */
            reason: string;
            /** Requested Bytes */
            requested_bytes: number;
        };
        /** CapacityRequestView */
        CapacityRequestView: {
            /**
             * Created At
             * Format: date-time
             */
            created_at: string;
            /** Decision Note */
            decision_note?: string | null;
            /**
             * Duration
             * @enum {string}
             */
            duration: "today" | "7d" | "30d";
            /** Expires At */
            expires_at?: string | null;
            /** Granted Bytes */
            granted_bytes?: number | null;
            /** Granted Duration */
            granted_duration?: ("today" | "7d" | "30d") | null;
            /** Id */
            id: string;
            /** Requested Bytes */
            requested_bytes: number;
            /**
             * State
             * @enum {string}
             */
            state: "pending" | "approved" | "declined";
        };
        /** Challenge */
        Challenge: {
            /** Csrf Token */
            csrf_token: string;
        };
        /** Decision */
        Decision: {
            /**
             * Duration
             * @default today
             * @enum {string}
             */
            duration: "today" | "7d" | "30d";
            /** Granted Bytes */
            granted_bytes?: number | null;
            /**
             * Note
             * @default
             */
            note: string;
            /**
             * Request Id
             * Format: uuid
             */
            request_id: string;
        };
        /** DeleteImpact */
        DeleteImpact: {
            /** Active Jobs */
            active_jobs: string[];
        };
        /** DeviceStart */
        DeviceStart: {
            /** Devicetoken */
            deviceToken: string;
            /** Email */
            email: string;
        };
        /** EggInteractiveResult */
        EggInteractiveResult: {
            /** Audio Base64 */
            audio_base64?: string | null;
            /**
             * Audio Start S
             * @default 0
             */
            audio_start_s: number;
            config: components["schemas"]["EggTaskConfig"];
            /** Input Sha256 */
            input_sha256: string;
            preview: components["schemas"]["EggPreviewData"];
            /** Psd Base64 */
            psd_base64: string;
            /** Sample Count */
            sample_count: number;
            /** Sample Rate Hz */
            sample_rate_hz: number;
            /** Selection */
            selection: {
                [key: string]: number;
            };
        };
        /** EggInverseData */
        EggInverseData: {
            /** Audio Db */
            audio_db: number[];
            /** Audio Values */
            audio_values: number[];
            /** Egg Db */
            egg_db: number[];
            /** Egg Values */
            egg_values: number[];
            /**
             * Fixed Window Crossings
             * @default null
             */
            fixed_window_crossings: number | null;
            /** Frequencies Hz */
            frequencies_hz: number[];
            /**
             * Full Egg Values
             * @default null
             */
            full_egg_values: number[] | null;
            /**
             * Gci Count
             * @default null
             */
            gci_count: number | null;
            /** Inverse Db */
            inverse_db: number[];
            /** Inverse Values */
            inverse_values: number[];
            /**
             * Lp Order
             * @default null
             */
            lp_order: number | null;
            /** Relative Times S */
            relative_times_s: number[];
            /**
             * Sample Rate Hz
             * @default null
             */
            sample_rate_hz: number | null;
            /**
             * Schema Version
             * @default egg-inverse-view/1
             * @constant
             */
            schema_version: "egg-inverse-view/1";
            /**
             * Spectral Policy
             * @default pad-44100-periodic-hamming-fft-80db-floor
             * @constant
             */
            spectral_policy: "pad-44100-periodic-hamming-fft-80db-floor";
        };
        /** EggManagedFile */
        EggManagedFile: {
            /** Expires At */
            expires_at: number | null;
            /** Id */
            id: string;
            /**
             * Kind
             * @default result
             * @constant
             */
            kind: "result";
            /** Name */
            name: string;
            /** Sha256 */
            sha256: string;
            /** Size Bytes */
            size_bytes: number;
        };
        /** EggManifest */
        EggManifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["EggManagedFile"][];
            /**
             * Format Revision
             * @default m03/1
             * @enum {string}
             */
            format_revision: "m03/1" | "m03/2";
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_egg_files";
            /**
             * Operation
             * @default egg_analysis
             * @constant
             */
            operation: "egg_analysis";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** EggPreviewData */
        EggPreviewData: {
            audio: components["schemas"]["EggSeries"];
            cq: components["schemas"]["EggSeries"];
            /**
             * Display Policy
             * @default legacy-roi-extent; grayscale-raster-only
             * @constant
             */
            display_policy: "legacy-roi-extent; grayscale-raster-only";
            egg: components["schemas"]["EggSeries"];
            /** Gci */
            gci: number[];
            gci_f0: components["schemas"]["EggSeries"];
            /** Goi */
            goi: number[];
            /** Micro Center */
            micro_center: number;
            /**
             * Micro Event Policy
             * @default raw-50ms-padding
             * @constant
             */
            micro_event_policy: "raw-50ms-padding";
            /**
             * Micro Sample Stride
             * @default 1
             */
            micro_sample_stride: number;
            /**
             * Micro Wave Policy
             * @default raw-100ms-padding-filter-crop
             * @constant
             */
            micro_wave_policy: "raw-100ms-padding-filter-crop";
            /** Micro Width Ms */
            micro_width_ms: number;
            /** Movement */
            movement: [
                number,
                string
            ][];
            praat: components["schemas"]["EggSeries"];
            /** Raster Shape */
            raster_shape: [
                number,
                number
            ];
            /** @default null */
            reaper: components["schemas"]["EggSeries"] | null;
            /**
             * Schema Version
             * @default egg-preview/1
             * @constant
             */
            schema_version: "egg-preview/1";
            /** Spectral Extent */
            spectral_extent: [
                number,
                number,
                number,
                number
            ];
            /** Spectral Shape */
            spectral_shape: [
                number,
                number
            ];
            sq: components["schemas"]["EggSeries"];
            /**
             * Suggested Db Range
             * @default null
             */
            suggested_db_range: [
                number,
                number
            ] | null;
            /** @default null */
            swift: components["schemas"]["EggSeries"] | null;
        };
        /** EggPreviewSession */
        EggPreviewSession: {
            /** Overview Base64 */
            overview_base64?: string | null;
            /** Sample Count */
            sample_count?: number | null;
            /** Sample Rate Hz */
            sample_rate_hz?: number | null;
            /**
             * Session Id
             * Format: uuid
             */
            session_id: string;
            /** Sha256 */
            sha256: string;
        };
        /** EggRequest */
        EggRequest: {
            audio: components["schemas"]["AcousticAssetRef"];
            config: components["schemas"]["EggTaskConfig"];
            /** Idempotency Key */
            idempotency_key: string;
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m03/1
             * @constant
             */
            schema_version: "m03/1";
        };
        /** EggSeries */
        EggSeries: {
            /** Times */
            times: number[];
            /** Values */
            values: (number | null)[];
        };
        /** EggTaskConfig */
        EggTaskConfig: {
            /**
             * Auto Prominence
             * @default true
             */
            auto_prominence: boolean;
            /**
             * Egg F0 Method
             * @default gci/1
             * @enum {string}
             */
            egg_f0_method: "gci/1" | "praat/2";
            /**
             * Export Policy
             * @default sample-aligned/1
             * @constant
             */
            export_policy: "sample-aligned/1";
            /** F0 Max Hz */
            f0_max_hz?: number | null;
            /** F0 Min Hz */
            f0_min_hz?: number | null;
            /**
             * F0 Policy
             * @default legacy/1
             * @enum {string}
             */
            f0_policy: "legacy/1" | "audio-f0/2";
            /**
             * Flip Channels
             * @default false
             */
            flip_channels: boolean;
            font?: components["schemas"]["FigureFontSnapshot"] | null;
            /**
             * Gci Method
             * @default slope
             * @enum {string}
             */
            gci_method: "slope" | "scale";
            /**
             * Generate Images
             * @default false
             */
            generate_images: boolean;
            /**
             * Glottal Movement
             * @default false
             */
            glottal_movement: boolean;
            /**
             * Goi Method
             * @default scale
             * @enum {string}
             */
            goi_method: "slope" | "scale";
            /**
             * Highpass Cutoff
             * @default 25
             */
            highpass_cutoff: number;
            /**
             * Keep Gci F0
             * @default true
             */
            keep_gci_f0: boolean;
            /**
             * Keep Praat F0
             * @default true
             */
            keep_praat_f0: boolean;
            /**
             * Keep Reaper F0
             * @default false
             */
            keep_reaper_f0: boolean;
            /**
             * Keep Swift F0
             * @default false
             */
            keep_swift_f0: boolean;
            /**
             * Lowpass Cutoff
             * @default 1000
             */
            lowpass_cutoff: number;
            /** Lp Order */
            lp_order?: number | null;
            /** Micro Center */
            micro_center?: number | null;
            /**
             * Micro Width Ms
             * @default 50
             */
            micro_width_ms: number;
            /**
             * Mode
             * @default single
             * @enum {string}
             */
            mode: "single" | "batch" | "inverse" | "preview";
            /**
             * Peak Prominence
             * @default 0.01
             */
            peak_prominence: number;
            /** Roi End */
            roi_end?: number | null;
            /**
             * Roi Start
             * @default 0
             */
            roi_start: number;
            /**
             * Signal Mode
             * @default filtered
             * @enum {string}
             */
            signal_mode: "raw" | "filtered";
            /**
             * Silence Threshold
             * @default 0.01
             */
            silence_threshold: number;
            /**
             * Spec Vmax
             * @default -10
             */
            spec_vmax: number;
            /**
             * Spec Vmin
             * @default -70
             */
            spec_vmin: number;
            /**
             * Spec Window Ms
             * @default 20
             */
            spec_window_ms: number;
            /**
             * Valley Prominence
             * @default 0.01
             */
            valley_prominence: number;
        };
        /** EmailAccepted */
        EmailAccepted: {
            /**
             * Accepted
             * @default true
             */
            accepted: boolean;
        };
        /** EmailInput */
        EmailInput: {
            /** Email */
            email: string;
        };
        /** ExportReceipt */
        ExportReceipt: {
            /** Assets */
            assets: string[];
        };
        /** FigureFontSnapshot */
        FigureFontSnapshot: {
            /**
             * Fallback Policy
             * @default strict
             * @enum {string}
             */
            fallback_policy: "strict" | "portable";
            /**
             * Ipa
             * @default Doulos SIL
             * @constant
             */
            ipa: "Doulos SIL";
            /**
             * Latin
             * @default Segoe UI
             */
            latin: string;
            /**
             * Schema Version
             * @default font/1
             * @constant
             */
            schema_version: "font/1";
            /**
             * Size Px
             * @default 12
             */
            size_px: number;
            /**
             * Zh
             * @default Microsoft YaHei
             */
            zh: string;
        };
        /** FileConfig */
        FileConfig: {
            /** Inputs */
            inputs?: string[];
            /**
             * Max Output Bytes
             * @default 16777216
             */
            max_output_bytes: number;
            /**
             * Probe Bytes
             * @default 16384
             */
            probe_bytes: number;
            /**
             * Probe Files
             * @default 2
             */
            probe_files: number;
        };
        /** FileJobInput */
        FileJobInput: {
            config?: components["schemas"]["FileConfig"];
            /** Idempotency Key */
            idempotency_key: string;
            /**
             * Operation
             * @enum {string}
             */
            operation: "storage_check" | "archive_zip" | "extract_zip";
            /** Project Id */
            project_id: string;
        };
        /** FileManifest */
        FileManifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["ResultFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_files";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** FinalizeInput */
        FinalizeInput: {
            /** Sha256 */
            sha256?: string | null;
        };
        /** FontCheckItem */
        FontCheckItem: {
            /** Available */
            available: boolean;
            /** Family */
            family?: string | null;
            /** Requested */
            requested: string;
            /**
             * Role
             * @enum {string}
             */
            role: "zh" | "latin" | "ipa";
            /** Sha256 */
            sha256?: string | null;
        };
        /** FontPreflight */
        FontPreflight: {
            /** Available */
            available: boolean;
            /** Fonts */
            fonts: components["schemas"]["FontCheckItem"][];
        };
        /** HTTPValidationError */
        HTTPValidationError: {
            /** Detail */
            detail?: components["schemas"]["ValidationError"][];
        };
        /** Health */
        Health: {
            /**
             * Api Version
             * @default 1.1.0
             */
            api_version: string;
            /** App Version */
            app_version: string;
            /** Core Version */
            core_version: string;
            /**
             * Mode
             * @enum {string}
             */
            mode: "local" | "server";
            /**
             * Status
             * @default ok
             * @constant
             */
            status: "ok";
        };
        /** ImageInput */
        ImageInput: {
            /** Data */
            data: string;
        };
        /** ImagePoint */
        ImagePoint: {
            /** X */
            x: number;
            /** Y */
            y: number;
        };
        /** JobEvent */
        JobEvent: {
            /** Code */
            code: string;
            /** Created At */
            created_at: number;
            /** Progress */
            progress: number;
            /** Sequence */
            sequence: number;
            /**
             * State
             * @enum {string}
             */
            state: "queued" | "running" | "cancel_requested" | "cancelled" | "failed" | "interrupted" | "succeeded";
        };
        /** JobEvents */
        JobEvents: {
            /** Events */
            events: components["schemas"]["JobEvent"][];
        };
        /** JobInput */
        JobInput: {
            config?: components["schemas"]["ProbeConfig"];
            /** Idempotency Key */
            idempotency_key: string;
            /**
             * Operation
             * @default pipeline_check
             * @constant
             */
            operation: "pipeline_check";
            /** Project Id */
            project_id: string;
        };
        /** JobList */
        JobList: {
            /** Jobs */
            jobs: components["schemas"]["JobView"][];
        };
        /** JobManifest */
        JobManifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "pipeline_check_metadata";
            /** Sample Count */
            sample_count: number;
            /** Sha256 */
            sha256: string;
        };
        /** JobView */
        JobView: {
            /** Created At */
            created_at: number;
            /** Error Code */
            error_code: string | null;
            /** Generation */
            generation: number;
            /** Id */
            id: string;
            /**
             * Operation
             * @default pipeline_check
             * @enum {string}
             */
            operation: "pipeline_check" | "storage_check" | "archive_zip" | "extract_zip" | "acoustic_analysis" | "textgrid_segment" | "spectrogram_to_audio" | "egg_analysis" | "lpc_analysis" | "pitch_manipulation" | "phonology_induction" | "speech_synthesis" | "phonation_synthesis" | "mfa_alignment" | "lip_analysis" | "recording_audio";
            /** Progress */
            progress: number;
            /** Project Id */
            project_id: string;
            /** Result Manifest */
            result_manifest: components["schemas"]["JobManifest"] | components["schemas"]["FileManifest"] | components["schemas"]["AcousticTaskManifest"] | components["schemas"]["Spec2WavManifest"] | components["schemas"]["EggManifest"] | components["schemas"]["LpcManifest"] | components["schemas"]["M08Manifest"] | components["schemas"]["M14Manifest"] | components["schemas"]["M06Manifest"] | components["schemas"]["M07Manifest"] | components["schemas"]["M11Manifest"] | components["schemas"]["M05Manifest"] | null;
            /** Retry Of */
            retry_of?: string | null;
            /**
             * State
             * @enum {string}
             */
            state: "queued" | "running" | "cancel_requested" | "cancelled" | "failed" | "interrupted" | "succeeded";
            /** Updated At */
            updated_at: number;
            /** Waiting Reason */
            waiting_reason?: string | null;
        };
        /** JointEggSettings */
        JointEggSettings: {
            /**
             * Auto Prominence
             * @default true
             */
            auto_prominence: boolean;
            /**
             * Derived
             * @default false
             */
            derived: boolean;
            /**
             * Egg Channel
             * @default 0
             */
            egg_channel: number;
            /**
             * F0 Method
             * @default gci/1
             * @enum {string}
             */
            f0_method: "gci/1" | "praat/2";
            /**
             * Gci Method
             * @default slope
             * @enum {string}
             */
            gci_method: "slope" | "scale";
            /**
             * Goi Method
             * @default scale
             * @enum {string}
             */
            goi_method: "slope" | "scale";
            /**
             * Highpass Cutoff
             * @default 25
             */
            highpass_cutoff: number;
            /**
             * Lowpass Cutoff
             * @default 2000
             */
            lowpass_cutoff: number;
            /**
             * Max Gap Ms
             * @default 50
             */
            max_gap_ms: number;
            /**
             * Peak Prominence
             * @default 0.01
             */
            peak_prominence: number;
            /**
             * Silence Threshold
             * @default 0.01
             */
            silence_threshold: number;
            /**
             * Smooth Ms
             * @default 20
             */
            smooth_ms: number;
            /**
             * Storage
             * @default aligned
             * @enum {string}
             */
            storage: "aligned" | "cycles";
            /**
             * Valley Prominence
             * @default 0.01
             */
            valley_prominence: number;
        };
        JsonValue: unknown;
        /** LocalM11ComponentRequest */
        LocalM11ComponentRequest: {
            /**
             * Action
             * @enum {string}
             */
            action: "check" | "import" | "install_zip" | "install_folder" | "download";
            /** Archive */
            archive?: string | null;
            /** Dictionary */
            dictionary?: string | null;
            /** Manifest */
            manifest?: string | null;
            /** Model */
            model?: string | null;
            /** Runtime */
            runtime?: string | null;
            /** Trusted Manifest Sha256 */
            trusted_manifest_sha256?: string | null;
        };
        /** LoginInput */
        LoginInput: {
            /** Password */
            password: string;
            /** Username */
            username: string;
        };
        /** LpcManifest */
        LpcManifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_lpc_files";
            /**
             * Operation
             * @default lpc_analysis
             * @constant
             */
            operation: "lpc_analysis";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** LpcRequest */
        LpcRequest: {
            audio: components["schemas"]["AcousticAssetRef"];
            config: components["schemas"]["LpcTaskConfig"];
            /** Idempotency Key */
            idempotency_key: string;
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m04/1
             * @constant
             */
            schema_version: "m04/1";
            textgrid?: components["schemas"]["AcousticAssetRef"] | null;
        };
        /** LpcSpectrumData */
        LpcSpectrumData: {
            /** Amp Max Db */
            amp_max_db: number;
            /** Amp Min Db */
            amp_min_db: number;
            /** Frequencies Hz */
            frequencies_hz: number[];
            /** Magnitude Db */
            magnitude_db: number[];
        };
        /** LpcTaskConfig */
        LpcTaskConfig: {
            /**
             * Amp Max Db
             * @default 35
             */
            amp_max_db: number;
            /**
             * Amp Min Db
             * @default -5
             */
            amp_min_db: number;
            /** Analysis Channel */
            analysis_channel?: number | null;
            /**
             * Dynamic Y
             * @default false
             */
            dynamic_y: boolean;
            font?: components["schemas"]["FigureFontSnapshot"];
            /**
             * Freq Max Hz
             * @default 8000
             */
            freq_max_hz: number;
            /**
             * Order
             * @default 50
             */
            order: number;
            /** Roi End */
            roi_end: number;
            /**
             * Roi Start
             * @default 0
             */
            roi_start: number;
            /** Tier Name */
            tier_name?: string | null;
        };
        /** M05Block */
        M05Block: {
            /** Base64 */
            base64: string;
            /** Offset */
            offset: number;
        };
        /** M05Config */
        M05Config: {
            /**
             * Animation
             * @default none
             * @enum {string}
             */
            animation: "none" | "mp4" | "gif";
            /**
             * Cutoff Hz
             * @default 15
             */
            cutoff_hz: number;
            /**
             * Filter Enabled
             * @default true
             */
            filter_enabled: boolean;
            /**
             * Offset
             * @default 0
             */
            offset: number;
            /**
             * Quality
             * @default standard
             * @enum {string}
             */
            quality: "high" | "standard" | "small";
        };
        /** M05Manifest */
        M05Manifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_m05_files";
            /**
             * Operation
             * @default lip_analysis
             * @constant
             */
            operation: "lip_analysis";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** M05Request */
        M05Request: {
            config?: components["schemas"]["M05Config"];
            /** Idempotency Key */
            idempotency_key: string;
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m05/1
             * @constant
             */
            schema_version: "m05/1";
            video: components["schemas"]["AcousticAssetRef"];
        };
        /** M05Upload */
        M05Upload: {
            /** Name */
            name: string;
            /** Size */
            size: number;
        };
        /** M06Manifest */
        M06Manifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_m06_files";
            /**
             * Operation
             * @default speech_synthesis
             * @constant
             */
            operation: "speech_synthesis";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** M06Request */
        M06Request: {
            /**
             * Action
             * @enum {string}
             */
            action: "generate" | "synthesize" | "extract";
            audio?: components["schemas"]["AcousticAssetRef"] | null;
            /** Idempotency Key */
            idempotency_key: string;
            parameters: components["schemas"]["AcousticAssetRef"];
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m06/1
             * @constant
             */
            schema_version: "m06/1";
        };
        /** M07Analysis */
        M07Analysis: {
            /**
             * F0 Backend
             * @default parselmouth
             * @enum {string}
             */
            f0_backend: "parselmouth" | "reaper" | "swift";
            /**
             * F0 Frame Interval Ms
             * @default 1
             */
            f0_frame_interval_ms: number;
            /**
             * Frame Length
             * @default 128
             */
            frame_length: number;
            /**
             * Frame Shift
             * @default 32
             */
            frame_shift: number;
            /**
             * Lpc Order
             * @default 20
             */
            lpc_order: number;
            /**
             * Max F0 Hz
             * @default 300
             */
            max_f0_hz: number;
            /**
             * Min F0 Hz
             * @default 50
             */
            min_f0_hz: number;
            /**
             * Negative Peak Threshold
             * @default -0.005
             */
            negative_peak_threshold: number;
            /**
             * Preemphasis
             * @default 0.98
             */
            preemphasis: number;
            /**
             * Pulse Inner Periods
             * @default 0.5
             */
            pulse_inner_periods: number;
            /**
             * Pulse Outer Periods
             * @default 1.5
             */
            pulse_outer_periods: number;
            /**
             * Silence Padding Ms
             * @default 8
             */
            silence_padding_ms: number;
            /**
             * Silence Threshold Db
             * @default -45
             */
            silence_threshold_db: number;
            /**
             * Target Sample Rate
             * @default 11025
             * @constant
             */
            target_sample_rate: 11025;
            /**
             * Trim Silence
             * @default true
             */
            trim_silence: boolean;
            /**
             * Voiced Margin Ms
             * @default 30
             */
            voiced_margin_ms: number;
            /**
             * Window Name
             * @default hamming
             * @enum {string}
             */
            window_name: "hamming" | "hann" | "blackman" | "rectangular";
        };
        /** M07Controls */
        M07Controls: {
            /** Axis */
            axis: number[];
            /** Source */
            source: number[];
            /** Target */
            target: number[];
        };
        /** M07Generation */
        M07Generation: {
            /**
             * Energy Match
             * @default true
             */
            energy_match: boolean;
            /**
             * Normalize To Source
             * @default true
             */
            normalize_to_source: boolean;
            /**
             * Output Peak Limit
             * @default 0.98
             */
            output_peak_limit: number;
            /**
             * Step Count
             * @default 9
             */
            step_count: number;
        };
        /** M07Manifest */
        M07Manifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_m07_files";
            /**
             * Operation
             * @default phonation_synthesis
             * @constant
             */
            operation: "phonation_synthesis";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** M07Request */
        M07Request: {
            /**
             * Action
             * @enum {string}
             */
            action: "analyze" | "apply" | "generate";
            /**
             * Alignment
             * @default normalize
             * @enum {string}
             */
            alignment: "normalize" | "onset";
            analysis?: components["schemas"]["M07Analysis"];
            /** Analysis Job Id */
            analysis_job_id?: string | null;
            /**
             * Batch Group Count
             * @default 1
             * @enum {integer}
             */
            batch_group_count: 1 | 6;
            /**
             * Batch Group Index
             * @default 0
             */
            batch_group_index: number;
            /** Batch Id */
            batch_id?: string | null;
            /**
             * Continuum Type
             * @default 2
             * @enum {integer}
             */
            continuum_type: 1 | 2 | 3;
            controls?: components["schemas"]["M07Controls"] | null;
            generation?: components["schemas"]["M07Generation"];
            /** Idempotency Key */
            idempotency_key: string;
            /**
             * Point Count
             * @default 21
             */
            point_count: number;
            /** Project Id */
            project_id: string;
            /**
             * Reverse Direction
             * @default false
             */
            reverse_direction: boolean;
            /**
             * Schema Version
             * @default m07/1
             * @constant
             */
            schema_version: "m07/1";
            source: components["schemas"]["AcousticAssetRef"];
            target: components["schemas"]["AcousticAssetRef"];
        };
        /** M08Config */
        M08Config: {
            /**
             * Action
             * @enum {string}
             */
            action: "preview" | "synthesize" | "transform" | "linear";
            /** End */
            end?: number | null;
            /**
             * F0 Method
             * @default praat
             * @enum {string}
             */
            f0_method: "praat" | "swift";
            /** Modified F0 */
            modified_f0?: number[] | null;
            /**
             * Offset
             * @default false
             */
            offset: boolean;
            /**
             * Pitch Hz
             * @default 0
             */
            pitch_hz: number;
            /**
             * Pitch Ratio
             * @default 1
             */
            pitch_ratio: number;
            /** Points */
            points?: components["schemas"]["M08Point"][];
            /**
             * Speed
             * @default 1
             */
            speed: number;
            /**
             * Start
             * @default 0
             */
            start: number;
        };
        /** M08Manage */
        M08Manage: {
            /** Ids */
            ids: string[];
            /** Names */
            names?: string[];
            /** Project Id */
            project_id: string;
            source: components["schemas"]["AcousticAssetRef"];
        };
        /** M08Manifest */
        M08Manifest: {
            /** Aliases */
            aliases?: {
                [key: string]: string;
            };
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Deleted */
            deleted?: string[];
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_m08_files";
            /**
             * Operation
             * @default pitch_manipulation
             * @constant
             */
            operation: "pitch_manipulation";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
            /** Saved */
            saved?: string[];
        };
        /** M08Point */
        M08Point: {
            /** Freqs */
            freqs: number[];
            /**
             * Mode
             * @default order
             * @enum {string}
             */
            mode: "full" | "order" | "reverse" | "constant";
            /** Time */
            time: number;
        };
        /** M08Request */
        M08Request: {
            audio: components["schemas"]["AcousticAssetRef"];
            config: components["schemas"]["M08Config"];
            /** Idempotency Key */
            idempotency_key: string;
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m08/1
             * @constant
             */
            schema_version: "m08/1";
        };
        /** M08Source */
        M08Source: {
            /** Project Id */
            project_id: string;
            source: components["schemas"]["AcousticAssetRef"];
        };
        /** M11Config */
        M11Config: {
            /**
             * Beam
             * @default 100
             */
            beam: number;
            /**
             * Retry Beam
             * @default 400
             */
            retry_beam: number;
        };
        /** M11CorpusItem */
        M11CorpusItem: {
            audio: components["schemas"]["AcousticAssetRef"];
            /** Name */
            name: string;
            transcript: components["schemas"]["AcousticAssetRef"];
            /**
             * Transcript Format
             * @default .lab
             * @enum {string}
             */
            transcript_format: ".lab" | ".txt" | ".TextGrid";
        };
        /** M11Manifest */
        M11Manifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_m11_files";
            /**
             * Operation
             * @default mfa_alignment
             * @constant
             */
            operation: "mfa_alignment";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** M11Request */
        M11Request: {
            config?: components["schemas"]["M11Config"];
            /** Corpus */
            corpus: components["schemas"]["M11CorpusItem"][];
            dictionary?: components["schemas"]["AcousticAssetRef"] | null;
            /** Idempotency Key */
            idempotency_key: string;
            /** Model Id */
            model_id: string;
            /** Project Id */
            project_id: string;
            /** Runtime Id */
            runtime_id: string;
            /**
             * Schema Version
             * @default m11/1
             * @constant
             */
            schema_version: "m11/1";
        };
        /** M14Config */
        M14Config: {
            /**
             * Action
             * @enum {string}
             */
            action: "inspect" | "preview" | "export";
            /**
             * Character Column
             * @default 1
             */
            character_column: number;
            /**
             * Computation Revision
             * @default m14/1
             * @enum {string}
             */
            computation_revision: "m14/1" | "m14/2";
            /**
             * Consonant Only As Zero Initial
             * @default true
             */
            consonant_only_as_zero_initial: boolean;
            /**
             * Delimiter
             * @default auto
             * @enum {string}
             */
            delimiter: "auto" | "tab" | "comma" | "semicolon" | "chinese_comma" | "space";
            /**
             * Encoding
             * @default auto
             * @enum {string}
             */
            encoding: "auto" | "utf-8-sig" | "gb18030" | "utf-16";
            font?: components["schemas"]["FigureFontSnapshot"] | null;
            /**
             * Ipa Column
             * @default 2
             */
            ipa_column: number;
            /**
             * Note Column
             * @default 3
             */
            note_column: number | null;
            settings?: components["schemas"]["M14Settings"] | null;
            /**
             * Skip First Row
             * @default true
             */
            skip_first_row: boolean;
            /**
             * Start Row
             * @default 2
             */
            start_row: number;
            /**
             * Table Index
             * @default 0
             */
            table_index: number;
        };
        /** M14Manifest */
        M14Manifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_m14_files";
            /**
             * Operation
             * @default phonology_induction
             * @constant
             */
            operation: "phonology_induction";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** M14Request */
        M14Request: {
            config: components["schemas"]["M14Config"];
            /** Idempotency Key */
            idempotency_key: string;
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m14/1
             * @constant
             */
            schema_version: "m14/1";
            table: components["schemas"]["AcousticAssetRef"];
        };
        /** M14Settings */
        M14Settings: {
            /** Final Map */
            final_map?: {
                [key: string]: string;
            };
            /** Final Order */
            final_order: string[];
            /** Initial Map */
            initial_map?: {
                [key: string]: string;
            };
            /** Initial Order */
            initial_order: string[];
            /** Tone Map */
            tone_map: {
                [key: string]: string;
            };
            /** Tone Order */
            tone_order: string[];
        };
        /** MailPreferences */
        MailPreferences: {
            /** Mailnotifications */
            mailNotifications: boolean;
        };
        /** ManagerPairing */
        ManagerPairing: {
            /** Code */
            code: string;
            /**
             * Name
             * @default 安卓管理端
             */
            name: string;
        };
        /** MessageInput */
        MessageInput: {
            /** Images */
            images?: components["schemas"]["ImageInput"][];
            /** Requestid */
            requestId: string;
            /**
             * Text
             * @default
             */
            text: string;
        };
        /** ModelDownload */
        ModelDownload: {
            /**
             * Kind
             * @default vocoder
             * @enum {string}
             */
            kind: "vocoder" | "amplitude_pipeline";
        };
        /** PaperRequest */
        PaperRequest: {
            /** Args */
            args?: {
                [key: string]: unknown;
            };
            /** Operation */
            operation: string;
        };
        /** ParameterTable */
        ParameterTable: {
            /** Columns */
            columns: string[];
            /** Kinds */
            kinds: ("number" | "text")[];
            /** Rows */
            rows: (number | string | null)[][];
            /**
             * Schema Version
             * @default m02/1
             * @constant
             */
            schema_version: "m02/1";
            /** Sha256 */
            sha256: string;
        };
        /** ParameterView */
        ParameterView: {
            /** End */
            end: number;
            /** Parameters */
            parameters?: string[];
            /**
             * Start
             * @default 0
             */
            start: number;
            /**
             * Width
             * @default 1200
             */
            width: number;
        };
        /** ParameterWindowRequest */
        ParameterWindowRequest: {
            /** Asset Id */
            asset_id: string;
            view?: components["schemas"]["ParameterView"] | null;
        };
        /** PreferencePatch */
        PreferencePatch: {
            /** Changes */
            changes: {
                [key: string]: components["schemas"]["JsonValue"];
            };
            /** Expected Revision */
            expected_revision: number;
        };
        /** PreferenceView */
        PreferenceView: {
            /**
             * Module
             * @enum {string}
             */
            module: "APP" | "M01" | "M02" | "M03" | "M04" | "M05" | "M06" | "M07" | "M08" | "M09" | "M10" | "M11" | "M12" | "M13" | "M14" | "M15" | "M16" | "M17" | "M18" | "M19";
            /** Revision */
            revision: number;
            /**
             * Updated At
             * Format: date-time
             */
            updated_at: string;
            /** Values */
            values: {
                [key: string]: components["schemas"]["JsonValue"];
            };
        };
        /** PreferencesView */
        PreferencesView: {
            /** Allowed Fields */
            allowed_fields: {
                [key: string]: string[];
            };
            /** Modules */
            modules: components["schemas"]["PreferenceView"][];
        };
        /** PresenceView */
        PresenceView: {
            /** Measured At */
            measured_at: number;
            /** Online Accounts */
            online_accounts: number;
            server?: components["schemas"]["ServerLoadView"] | null;
            /**
             * Window Seconds
             * @default 90
             */
            window_seconds: number;
        };
        /** PreviewInterval */
        PreviewInterval: {
            /** Text */
            text: string;
            /** Xmax */
            xmax: number;
            /** Xmin */
            xmin: number;
        };
        /** PreviewTier */
        PreviewTier: {
            /** Intervals */
            intervals: components["schemas"]["PreviewInterval"][];
            /** Name */
            name: string;
        };
        /** ProbeConfig */
        ProbeConfig: {
            /**
             * Sample Count
             * @default 4096
             */
            sample_count: number;
            /**
             * Seed
             * @default 0
             */
            seed: number;
        };
        /** ProjectInput */
        ProjectInput: {
            /** Name */
            name: string;
        };
        /** ProjectList */
        ProjectList: {
            /** Projects */
            projects: components["schemas"]["ProjectView"][];
        };
        /** ProjectView */
        ProjectView: {
            /**
             * Created At
             * Format: date-time
             */
            created_at: string;
            /** Id */
            id: string;
            /** Name */
            name: string;
        };
        /** PublicAccountOptions */
        PublicAccountOptions: {
            /**
             * Ephemeral Workspaces
             * @default false
             */
            ephemeral_workspaces: boolean;
            /** Password Recovery */
            password_recovery: boolean;
            /** Registration */
            registration: boolean;
        };
        /** QuotaChange */
        QuotaChange: {
            /** Owner Id */
            owner_id?: string | null;
            /** Quota Bytes */
            quota_bytes: number;
        };
        /** ReadInput */
        ReadInput: {
            /** Through */
            through: number;
        };
        /** RecordingConfig */
        RecordingConfig: {
            /**
             * Action
             * @enum {string}
             */
            action: "noise" | "denoise" | "gain" | "keep" | "delete" | "cut" | "paste" | "export";
            /**
             * Auto Noise
             * @default false
             */
            auto_noise: boolean;
            /**
             * Channel
             * @default 0
             */
            channel: number;
            /** Channels */
            channels?: number[];
            /** End */
            end?: number | null;
            /**
             * Gain Db
             * @default 0
             */
            gain_db: number;
            /** Hashes */
            hashes: {
                [key: string]: string;
            };
            /** Inputs */
            inputs: string[];
            /**
             * Max Output Bytes
             * @default 310000000
             */
            max_output_bytes: number;
            /**
             * Method
             * @default spectral
             * @enum {string}
             */
            method: "spectral" | "dpdfnet";
            /** Reference End */
            reference_end?: number | null;
            /** Reference Roles */
            reference_roles?: ("microphone" | "egg" | "other")[] | null;
            /**
             * Reference Start
             * @default 0
             */
            reference_start: number;
            /** Roles */
            roles: ("microphone" | "egg" | "other")[];
            /**
             * Start
             * @default 0
             */
            start: number;
            /**
             * Strength
             * @default 1
             */
            strength: number;
            /**
             * Subtype
             * @default FLOAT
             * @enum {string}
             */
            subtype: "FLOAT" | "PCM_24" | "PCM_16";
        };
        /** RecordingRequest */
        RecordingRequest: {
            config: components["schemas"]["RecordingConfig"];
            /** Idempotency Key */
            idempotency_key: string;
            /**
             * Operation
             * @default recording_audio
             * @constant
             */
            operation: "recording_audio";
            /** Project Id */
            project_id: string;
        };
        /** RegisterInput */
        RegisterInput: {
            /** Email */
            email: string;
            /** Password */
            password: string;
            /** Username */
            username: string;
        };
        /** ResetPasswordInput */
        ResetPasswordInput: {
            /** Password */
            password: string;
            /** Token */
            token: string;
        };
        /** ResultFile */
        ResultFile: {
            /** Expires At */
            expires_at: number;
            /** Id */
            id: string;
            /**
             * Kind
             * @enum {string}
             */
            kind: "result" | "archive";
            /** Name */
            name: string;
            /** Sha256 */
            sha256: string;
            /** Size Bytes */
            size_bytes: number;
        };
        /** ResultManifestEnvelope */
        ResultManifestEnvelope: {
            /** Manifest */
            manifest: components["schemas"]["JobManifest"] | components["schemas"]["FileManifest"] | components["schemas"]["AcousticFileManifest"] | components["schemas"]["AcousticTaskManifest"] | components["schemas"]["Spec2WavManifest"] | components["schemas"]["EggManifest"] | components["schemas"]["LpcManifest"] | components["schemas"]["M08Manifest"] | components["schemas"]["M14Manifest"] | components["schemas"]["M06Manifest"] | components["schemas"]["M07Manifest"] | components["schemas"]["M11Manifest"] | components["schemas"]["M05Manifest"];
        };
        /** RetentionPolicy */
        RetentionPolicy: {
            /**
             * Clean Unused Inputs
             * @default false
             */
            clean_unused_inputs: boolean;
            /** Days */
            days: number;
            /** Enabled */
            enabled: boolean;
            /**
             * Exported Cache Days
             * @default 1
             */
            exported_cache_days: number;
        };
        /** RetryInput */
        RetryInput: {
            /** Idempotency Key */
            idempotency_key: string;
        };
        /**
         * Selection
         * @description Integer sample-frame interval [start_sample, end_sample).
         */
        Selection: {
            /** End Sample */
            end_sample: number;
            /** Sample Rate Hz */
            sample_rate_hz: number;
            /** Start Sample */
            start_sample: number;
        };
        /** ServerLoadView */
        ServerLoadView: {
            /** Cpu Percent */
            cpu_percent?: number | null;
            /** Measured At */
            measured_at: number;
            /** Memory Percent */
            memory_percent?: number | null;
            /** Running Tasks */
            running_tasks: number;
            /** Task Slots */
            task_slots: number;
            /** Waiting Tasks */
            waiting_tasks: number;
        };
        /** SessionView */
        SessionView: {
            /** Csrf Token */
            csrf_token: string;
            /**
             * Expires At
             * Format: date-time
             */
            expires_at: string;
            user: components["schemas"]["UserView"];
        };
        /** Spec2WavConfig */
        Spec2WavConfig: {
            /**
             * Algorithm
             * @default griffin_lim
             * @enum {string}
             */
            algorithm: "griffin_lim" | "neural_pipeline" | "amplitude_pipeline";
            /**
             * Audio Fft
             * @default 1024
             * @enum {integer}
             */
            audio_fft: 512 | 1024 | 2048;
            /**
             * Auto Parameters
             * @default false
             */
            auto_parameters: boolean;
            /**
             * Channel
             * @default 0
             */
            channel: number;
            /** Corners */
            corners?: components["schemas"]["ImagePoint"][] | null;
            /** Dynamic Known */
            dynamic_known?: boolean | null;
            /**
             * Dynamic Range
             * @default 60
             */
            dynamic_range: number;
            /**
             * Freq End
             * @default 11025
             */
            freq_end: number;
            /**
             * Freq Start
             * @default 0
             */
            freq_start: number;
            /**
             * Frequency Axis
             * @default linear
             * @enum {string}
             */
            frequency_axis: "linear" | "log";
            /**
             * Inference Device
             * @default auto
             * @enum {string}
             */
            inference_device: "auto" | "cpu" | "cuda";
            /**
             * Invert Image
             * @default false
             */
            invert_image: boolean;
            /**
             * Max Db
             * @default 0
             */
            max_db: number;
            /**
             * Min Db
             * @default -30
             */
            min_db: number;
            /**
             * Mode
             * @default image
             * @enum {string}
             */
            mode: "image" | "image_draw" | "audio_draw";
            /**
             * N Iter
             * @default 32
             */
            n_iter: number;
            /**
             * Phase Initialization
             * @default auto
             * @enum {string}
             */
            phase_initialization: "auto" | "pulse" | "random";
            /**
             * Reconstruction Profile
             * @default legacy
             * @enum {string}
             */
            reconstruction_profile: "legacy" | "calibrated";
            /**
             * Seed
             * @default 0
             */
            seed: number;
            /** Strokes */
            strokes?: components["schemas"]["SpectralStroke"][];
            /**
             * Target Sr
             * @default 44100
             * @enum {integer}
             */
            target_sr: 0 | 8000 | 16000 | 22050 | 24000 | 32000 | 44100 | 48000 | 96000;
            /**
             * Time End
             * @default 1
             */
            time_end: number;
            /**
             * Time Start
             * @default 0
             */
            time_start: number;
            /**
             * Vocoder
             * @default none
             * @enum {string}
             */
            vocoder: "none" | "bigvgan";
            /**
             * Win Length Ms
             * @default 10
             */
            win_length_ms: number;
            /** Window Known */
            window_known?: boolean | null;
        };
        /** Spec2WavManifest */
        Spec2WavManifest: {
            /**
             * Complete
             * @default true
             * @constant
             */
            complete: true;
            /** Core Version */
            core_version: string;
            /** Files */
            files: components["schemas"]["AcousticManagedFile"][];
            /**
             * @description discriminator enum property added by openapi-typescript
             * @enum {string}
             */
            kind: "managed_spec2wav_files";
            /**
             * Operation
             * @default spectrogram_to_audio
             * @constant
             */
            operation: "spectrogram_to_audio";
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
        };
        /** Spec2WavPreview */
        Spec2WavPreview: {
            /** Channel */
            channel?: number | null;
            /** Channels */
            channels?: number | null;
            /** Duration */
            duration?: number | null;
            /** Dynamic Range */
            dynamic_range?: number | null;
            /** Height */
            height: number;
            /** Hop Length */
            hop_length?: number | null;
            /** Image Base64 */
            image_base64: string;
            /** N Fft */
            n_fft?: number | null;
            /** Prediction */
            prediction?: {
                [key: string]: unknown;
            } | null;
            /** Reference Amplitude */
            reference_amplitude?: number | null;
            /** Sample Rate */
            sample_rate?: number | null;
            /** Samples */
            samples?: number | null;
            /** Source Sha256 */
            source_sha256: string;
            /** Width */
            width: number;
        };
        /** Spec2WavRequest */
        Spec2WavRequest: {
            config: components["schemas"]["Spec2WavConfig"];
            /** Idempotency Key */
            idempotency_key: string;
            image: components["schemas"]["AcousticAssetRef"];
            /** Project Id */
            project_id: string;
            /**
             * Schema Version
             * @default m09/1
             * @constant
             */
            schema_version: "m09/1";
        };
        /** SpectralStroke */
        SpectralStroke: {
            /** Canvas Height */
            canvas_height?: number | null;
            /** Canvas Width */
            canvas_width?: number | null;
            /**
             * Color
             * @default 0
             * @enum {integer}
             */
            color: 0 | 255;
            /** Frequency Fraction */
            frequency_fraction?: number | null;
            /**
             * Opacity
             * @default 1
             */
            opacity: number;
            /** Points */
            points: components["schemas"]["ImagePoint"][];
            /**
             * Size
             * @default 12
             */
            size: number;
            /**
             * Size Unit
             * @default legacy
             * @enum {string}
             */
            size_unit: "legacy" | "px";
        };
        /** SpectrogramPreview */
        SpectrogramPreview: {
            /** Backend */
            backend: string;
            /** Dx */
            dx: number;
            /** Dy */
            dy: number;
            /** Dynamic Range */
            dynamic_range: number;
            /** End */
            end: number;
            /** Frequency Max */
            frequency_max: number;
            /** Height */
            height: number;
            /** Parselmouth Version */
            parselmouth_version: string;
            /** Pixels Base64 */
            pixels_base64: string;
            /** Praat Version */
            praat_version: string;
            /** Preemphasis */
            preemphasis: number;
            /** Sha256 */
            sha256: string;
            /** Start */
            start: number;
            /** Time Step */
            time_step: number;
            /** Width */
            width: number;
            /** Window Length */
            window_length: number;
            /** X1 */
            x1: number;
            /** Y1 */
            y1: number;
        };
        /** StatusInput */
        StatusInput: {
            /** Status */
            status: string;
        };
        /** StorageUsage */
        StorageUsage: {
            /** Available Bytes */
            available_bytes: number;
            /** Frozen */
            frozen: boolean;
            /**
             * Over Quota
             * @default false
             */
            over_quota: boolean;
            /**
             * Policy Version
             * @default 1
             * @enum {integer}
             */
            policy_version: 1 | 2;
            /** Quota Bytes */
            quota_bytes: number;
            /** Ready */
            ready: boolean;
            /** Reserved Bytes */
            reserved_bytes: number;
            /**
             * Retention Seconds
             * @default 604800
             */
            retention_seconds: number;
            /** Server Space Low */
            server_space_low?: boolean | null;
            /** Upload Limit Bytes */
            upload_limit_bytes?: number | null;
            /** Used Bytes */
            used_bytes: number;
            /** Workspace Policy Version */
            workspace_policy_version?: 1 | null;
        };
        /** TextGridPreview */
        TextGridPreview: {
            /** Asset Id */
            asset_id: string;
            /** Sha256 */
            sha256: string;
            /** Tiers */
            tiers: components["schemas"]["PreviewTier"][];
        };
        /** Track */
        Track: {
            /** Analysis Config Hash */
            analysis_config_hash: string;
            /** Backend */
            backend: string;
            /** Parameter Key */
            parameter_key: string;
            /** Reason */
            reason: (string | null)[];
            /** Source Ids */
            source_ids: string[];
            /** Times S */
            times_s: number[];
            /**
             * Unit
             * @description Explicit scientific unit, e.g. Hz, dB, s, %, or 1; parameter mapping is audited in P03.
             */
            unit: string;
            /** Validity */
            validity: ("valid" | "unvoiced" | "missing" | "failed")[];
            /** Values */
            values: (number | null)[];
        };
        /** TrashInput */
        TrashInput: {
            /** Through */
            through: number;
        };
        /** UploadInput */
        UploadInput: {
            /** Expected Bytes */
            expected_bytes?: number | null;
            /** Idempotency Key */
            idempotency_key: string;
            /** Name */
            name: string;
            /**
             * Project Id
             * Format: uuid
             */
            project_id: string;
        };
        /** UserView */
        UserView: {
            /** Id */
            id: string;
            /** Username */
            username: string;
        };
        /** ValidationError */
        ValidationError: {
            /** Context */
            ctx?: Record<string, never>;
            /** Input */
            input?: unknown;
            /** Location */
            loc: (string | number)[];
            /** Message */
            msg: string;
            /** Error Type */
            type: string;
        };
        /** VerifyEmailInput */
        VerifyEmailInput: {
            /** Token */
            token: string;
        };
        /** VerifyFinish */
        VerifyFinish: {
            /** Challenge */
            challenge: string;
            /** Code */
            code: string;
        };
        /** VerifyStart */
        VerifyStart: {
            /** Email */
            email: string;
        };
        /** Viewport */
        Viewport: {
            audio: components["schemas"]["Audio"];
            selection: components["schemas"]["Selection"];
            /** Tracks */
            tracks: components["schemas"]["Track"][];
        };
        /** VocalCall */
        VocalCall: {
            /** Body */
            body?: {
                [key: string]: unknown;
            };
            /** Op */
            op: string;
        };
        /** VocalSessionView */
        VocalSessionView: {
            /** Id */
            id: string;
            /** Idle Seconds */
            idle_seconds: number;
        };
        /** WebFeedbackRequest */
        WebFeedbackRequest: {
            /** Args */
            args?: {
                [key: string]: unknown;
            };
            /**
             * Operation
             * @enum {string}
             */
            operation: "status" | "health" | "unread" | "messages" | "send" | "read" | "setMailNotifications";
        };
        /** WorkspaceHeartbeat */
        WorkspaceHeartbeat: {
            /** Generation */
            generation: number;
            /** Id */
            id: string;
        };
        /** WorkspaceOpen */
        WorkspaceOpen: {
            /**
             * Fresh
             * @default false
             */
            fresh: boolean;
        };
        /** WorkspaceView */
        WorkspaceView: {
            /** Expires At */
            expires_at: number;
            /** Generation */
            generation: number;
            /**
             * Grace Seconds
             * @default 1800
             */
            grace_seconds: number;
            /** Id */
            id: string;
            /** Last Seen */
            last_seen: number;
        };
    };
    responses: never;
    parameters: never;
    requestBodies: never;
    headers: never;
    pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
    list_assets: {
        parameters: {
            query: {
                project_id: string;
                order?: "expires" | "size" | "created";
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AssetList"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_asset: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AssetView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    delete_asset: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AssetView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    download_asset: {
        parameters: {
            query?: {
                expected_account?: string | null;
            };
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/octet-stream": unknown;
                };
            };
            /** @description Partial content */
            206: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Invalid or unsatisfiable single range */
            416: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_delete_impact: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["DeleteImpact"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    open_asset_egg_preview: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["EggPreviewSession"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    update_asset_egg_preview: {
        parameters: {
            query?: {
                auto_db?: boolean;
                need_audio?: boolean;
            };
            header?: never;
            path: {
                asset_id: string;
                session_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["EggTaskConfig"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["EggInteractiveResult"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    close_asset_egg_preview: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
                session_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    asset_parameter_table: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ParameterTable"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    recording_spectrogram_preview: {
        parameters: {
            query: {
                start: number;
                end: number;
                channel?: number;
                width?: number;
            };
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    asset_spectrogram_preview: {
        parameters: {
            query: {
                channel: number;
                start: number;
                end: number;
                width?: number;
            };
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SpectrogramPreview"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    preview_textgrid: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["TextGridPreview"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_login_challenge: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Challenge"];
                };
            };
        };
    };
    request_password_recovery: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["EmailInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            202: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["EmailAccepted"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    login_account: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["LoginInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SessionView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    logout_account: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
        };
    };
    get_current_account: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SessionView"];
                };
            };
        };
    };
    public_account_options: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["PublicAccountOptions"];
                };
            };
        };
    };
    request_registration: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["RegisterInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            202: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["EmailAccepted"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    reset_password: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ResetPasswordInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    verify_registration: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["VerifyEmailInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_capabilities: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Capabilities"];
                };
            };
        };
    };
    admin_conversations_api_v1_feedback_admin_conversations_get: {
        parameters: {
            query?: {
                includeTrash?: boolean;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    admin_conversation_api_v1_feedback_admin_conversations__owner__get: {
        parameters: {
            query?: {
                after?: number;
            };
            header?: never;
            path: {
                owner: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    admin_send_api_v1_feedback_admin_conversations__owner__messages_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                owner: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["MessageInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    admin_read_api_v1_feedback_admin_conversations__owner__read_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                owner: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ReadInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    restore_api_v1_feedback_admin_conversations__owner__restore_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                owner: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    status_api_v1_feedback_admin_conversations__owner__status_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                owner: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["StatusInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    trash_api_v1_feedback_admin_conversations__owner__trash_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                owner: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["TrashInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    devices_api_v1_feedback_admin_devices_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    pairing_api_v1_feedback_admin_devices_pairing_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    pair_complete_api_v1_feedback_admin_devices_pairing_complete_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ManagerPairing"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    revoke_api_v1_feedback_admin_devices__device_id__revoke_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                device_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    stream_api_v1_feedback_admin_events_get: {
        parameters: {
            query?: {
                after?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    retry_api_v1_feedback_admin_mail__mid__retry_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                mid: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    web_decision_api_v1_feedback_admin_web_decision_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["Decision"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    web_quota_api_v1_feedback_admin_web_quota_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["QuotaChange"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    web_requests_api_v1_feedback_admin_web_requests_get: {
        parameters: {
            query?: {
                state?: "pending" | "approved" | "declined";
                before?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    web_status_api_v1_feedback_admin_web_status_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    conversation_api_v1_feedback_conversation_get: {
        parameters: {
            query?: {
                after?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    health_api_v1_feedback_health_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    device_start_api_v1_feedback_identity_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["DeviceStart"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    account_feedback_api_v1_feedback_internal_web_operation_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["AccountFeedbackInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    send_api_v1_feedback_messages_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["MessageInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    preferences_api_v1_feedback_preferences_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["MailPreferences"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    read_api_v1_feedback_read_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ReadInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    unread_api_v1_feedback_unread_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    start_api_v1_feedback_verification_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["VerifyStart"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    complete_api_v1_feedback_verification_complete_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["VerifyFinish"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_health: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Health"];
                };
            };
        };
    };
    list_jobs: {
        parameters: {
            query: {
                project_id: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobList"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["JobInput"] | components["schemas"]["FileJobInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_acoustic_batch: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["BatchRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BatchView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_acoustic_batches: {
        parameters: {
            query: {
                project_id: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BatchList"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_acoustic_batch: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                batch_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BatchView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    cancel_acoustic_batch: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                batch_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BatchView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_egg_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["EggRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    check_egg_export_fonts: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["FigureFontSnapshot"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["FontPreflight"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    register_local_acoustic_input: {
        parameters: {
            query: {
                role: string;
                name: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    stream_local_acoustic_input: {
        parameters: {
            query: {
                role: string;
                name: string;
                size: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    convert_local_legacy_lip: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    read_local_parameter_window: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ParameterWindowRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    read_local_acoustic_result: {
        parameters: {
            query?: {
                offset?: number;
                size?: number;
            };
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    local_storage_status: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    clean_expired_local_results: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    clear_all_local_result_caches: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    acknowledge_local_export: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ExportReceipt"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    configure_local_retention: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["RetentionPolicy"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_lpc_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["LpcRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    check_lpc_export_fonts: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["FigureFontSnapshot"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["FontPreflight"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    lip_catalog: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    create_lip_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M05Request"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    begin_local_lip_video: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M05Upload"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    write_local_lip_video: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                key: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M05Block"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    abort_local_lip_video: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                key: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    finalize_local_lip_video: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                key: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    render_lip_animation: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                key: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M05Config"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_speech_synthesis_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M06Request"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_phonation_synthesis_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M07Request"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_m08_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M08Request"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    m08_history: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M08Source"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_m08_results: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                project_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    remove_m08_results: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M08Manage"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    rename_m08_results: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M08Manage"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    save_m08_result: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M08Manage"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    mfa_component_catalog: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    manage_local_mfa_component: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["LocalM11ComponentRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_mfa_alignment_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M11Request"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_phonology_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["M14Request"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_recording_processing_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["RecordingRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    recording_live_spectrogram: {
        parameters: {
            query: {
                start: number;
                end: number;
                channel?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    read_recording_project: {
        parameters: {
            query: {
                project_id: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    save_recording_project: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": {
                    [key: string]: unknown;
                };
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    find_acoustic_parent: {
        parameters: {
            query: {
                project_id: string;
                sha256: string;
                table?: boolean;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    create_spec2wav_job: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["Spec2WavRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    preview_spec2wav_source: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["Spec2WavRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Spec2WavPreview"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    local_vocoder_status: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    download_local_vocoder: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: {
            content: {
                "application/json": components["schemas"]["ModelDownload"] | null;
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_job: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    cancel_job: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_job_events: {
        parameters: {
            query?: {
                after?: number;
            };
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobEvents"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    retry_job: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["RetryInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["JobView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    paper_request: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                project_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["PaperRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_account_preferences: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["PreferencesView"];
                };
            };
        };
    };
    patch_account_preferences: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                module: "APP" | "M01" | "M02" | "M03" | "M04" | "M05" | "M06" | "M07" | "M08" | "M09" | "M10" | "M11" | "M12" | "M13" | "M14" | "M15" | "M16" | "M17" | "M18" | "M19";
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["PreferencePatch"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["PreferenceView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    open_local_egg_preview: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["EggPreviewSession"];
                };
            };
        };
    };
    update_local_egg_preview: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                session_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["EggTaskConfig"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["EggInteractiveResult"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    close_local_egg_preview: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                session_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    local_parameter_table: {
        parameters: {
            query: {
                name: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ParameterTable"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    local_spectrogram_preview: {
        parameters: {
            query: {
                channel: number;
                start: number;
                end: number;
                width?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SpectrogramPreview"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_projects: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ProjectList"];
                };
            };
        };
    };
    create_project: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ProjectInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ProjectView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_project: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                project_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ProjectView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    rename_project: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                project_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ProjectInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ProjectView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_storage_usage: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["StorageUsage"];
                };
            };
        };
    };
    create_upload: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["UploadInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AssetView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    append_upload_block: {
        parameters: {
            query: {
                offset: number;
            };
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/octet-stream": string;
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AssetView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    finalize_upload: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                asset_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["FinalizeInput"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AssetView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    open_vocal_session: {
        parameters: {
            query: {
                project_id: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["VocalSessionView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    invoke_vocal_session: {
        parameters: {
            query: {
                project_id: string;
            };
            header?: never;
            path: {
                session_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["VocalCall"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    close_vocal_session: {
        parameters: {
            query: {
                project_id: string;
            };
            header?: never;
            path: {
                session_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    account_feedback_operation: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["WebFeedbackRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_web_capacity_request: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CapacityRequestView"] | null;
                };
            };
        };
    };
    request_web_capacity: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["CapacityRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CapacityRequestView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    open_default_web_project: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ProjectView"];
                };
            };
        };
    };
    heartbeat_web_workspace: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["WorkspaceHeartbeat"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["WorkspaceView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    open_web_workspace: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["WorkspaceOpen"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["WorkspaceView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_web_presence: {
        parameters: {
            query?: {
                include_load?: boolean;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["PresenceView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_web_server_load: {
        parameters: {
            query?: {
                details?: boolean;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ServerLoadView"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
}
