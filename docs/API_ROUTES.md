# Routes (generated from app.url_map)

| Path | Methods | Endpoint |
|---|---|---|
| `/` | GET | `home` |
| `/account/block/<user_id>` | POST | `account.block` |
| `/account/delete` | POST | `account.delete` |
| `/account/export` | GET | `account.export` |
| `/account/login-otp` | POST | `account.login_otp` |
| `/account/password` | POST | `account.password` |
| `/account/privacy` | POST | `account.privacy` |
| `/account/report/<user_id>` | POST | `account.report` |
| `/account/settings` | GET | `account.settings` |
| `/account/unblock/<user_id>` | POST | `account.unblock` |
| `/admin/analytics` | GET | `admin.analytics_page` |
| `/admin/audit` | GET | `admin_ai.audit` |
| `/admin/dashboard` | GET | `admin.dashboard` |
| `/admin/evaluation` | GET | `admin.evaluation_page` |
| `/admin/evaluation/run` | POST | `admin.run_evaluation` |
| `/admin/export/<kind>.csv` | GET | `admin_ai.export_csv` |
| `/admin/flagged` | GET | `admin_ai.flagged` |
| `/admin/flagged/<flag_id>/review` | POST | `admin_ai.review_flag` |
| `/admin/flagged/scan` | POST | `admin_ai.scan_flags` |
| `/admin/insights` | GET | `admin_ai.insights` |
| `/admin/reports` | GET | `admin_ai.reports` |
| `/admin/reports/<report_id>/status` | POST | `admin_ai.report_status` |
| `/admin/users/<user_id>/reactivate` | POST | `admin_ai.reactivate` |
| `/admin/users/<user_id>/suspend` | POST | `admin_ai.suspend` |
| `/ai-recommendations/` | GET | `recommend.index` |
| `/ai-recommendations/api/freelancer` | GET | `recommend.api_freelancer` |
| `/ai-recommendations/api/project/<project_id>` | GET | `recommend.api_project` |
| `/ai-recommendations/api/save` | POST | `recommend.api_save` |
| `/ai-recommendations/project/<project_id>` | GET | `recommend.project` |
| `/applications/<application_id>` | GET | `applications.detail` |
| `/applications/<application_id>/status` | POST | `applications.update_status` |
| `/applications/<application_id>/withdraw` | POST | `applications.withdraw` |
| `/applications/apply/<project_id>` | GET, POST | `applications.apply` |
| `/applications/mine` | GET | `applications.mine` |
| `/applications/project/<project_id>` | GET | `applications.for_project` |
| `/applications/received` | GET | `applications.received` |
| `/assistant/` | GET | `assistant.index` |
| `/assistant/generate` | POST | `assistant.generate` |
| `/assistant/save` | POST | `assistant.save` |
| `/assistant/saved` | GET | `assistant.saved` |
| `/assistant/saved/<content_id>/delete` | POST | `assistant.delete` |
| `/auth/forgot` | GET, POST | `auth_extra.forgot` |
| `/auth/google` | GET | `auth_extra.google` |
| `/auth/google/callback` | GET | `auth_extra.google_callback` |
| `/auth/google/choose` | GET, POST | `auth_extra.google_choose` |
| `/auth/login-otp` | GET, POST | `auth_extra.login_otp` |
| `/auth/reset/<token>` | GET, POST | `auth_extra.reset` |
| `/auth/verify` | GET, POST | `auth_extra.verify` |
| `/auth/verify/<token>` | GET, POST | `auth_extra.verify_link` |
| `/auth/verify/resend` | POST | `auth_extra.resend_verification` |
| `/budget/` | GET | `budget.index` |
| `/budget/api/estimate` | POST | `budget.api_estimate` |
| `/budget/api/risk` | POST | `budget.api_risk` |
| `/chatbot/clear` | POST | `chatbot.clear` |
| `/chatbot/history` | GET | `chatbot.history` |
| `/chatbot/message` | POST | `chatbot.message` |
| `/client/dashboard` | GET | `client.dashboard` |
| `/client/profile` | GET, POST | `client.profile` |
| `/client/projects` | GET | `client.my_projects` |
| `/client/projects/<project_id>` | GET | `client.project_detail` |
| `/client/projects/<project_id>/delete` | POST | `client.delete_project_route` |
| `/client/projects/<project_id>/edit` | GET, POST | `client.edit_project` |
| `/client/projects/<project_id>/recommendations` | GET | `client.project_recommendations` |
| `/client/projects/create` | GET, POST | `client.create_project_route` |
| `/clients/<user_id>` | GET | `reviews.client_profile` |
| `/files/<file_id>` | GET | `files.download` |
| `/freelancer/dashboard` | GET | `freelancer.dashboard` |
| `/freelancer/profile` | GET, POST | `freelancer.profile` |
| `/freelancer/recommendations` | GET | `freelancer.recommended_projects` |
| `/freelancers/` | GET | `freelancers.browse` |
| `/freelancers/<user_id>` | GET | `freelancers.public_profile` |
| `/healthz` | GET | `healthz` |
| `/jobs/` | GET | `jobs.browse` |
| `/jobs/<job_id>` | GET | `jobs.detail` |
| `/login` | GET, POST | `auth.login` |
| `/logout` | GET | `auth.logout` |
| `/messages/` | GET | `messaging.inbox` |
| `/messages/<conv_id>` | GET | `messaging.thread` |
| `/messages/<conv_id>/block` | POST | `messaging.block` |
| `/messages/<conv_id>/history` | GET | `messaging.history` |
| `/messages/<conv_id>/read` | POST | `messaging.read` |
| `/messages/<conv_id>/report` | POST | `messaging.report` |
| `/messages/<conv_id>/send` | POST | `messaging.send` |
| `/messages/<conv_id>/unblock` | POST | `messaging.unblock` |
| `/messages/<conv_id>/upload` | POST | `messaging.upload` |
| `/messages/api/conversations` | GET | `messaging.api_conversations` |
| `/messages/api/unread` | GET | `messaging.api_unread` |
| `/messages/start/<user_id>` | GET, POST | `messaging.start` |
| `/notifications/` | GET | `notifications.center` |
| `/notifications/<notification_id>/read` | POST | `notifications.mark_read` |
| `/notifications/<notification_id>/unread` | POST | `notifications.mark_unread` |
| `/notifications/api/recent` | GET | `notifications.api_recent` |
| `/notifications/read-all` | POST | `notifications.read_all` |
| `/portfolio/` | GET | `portfolio.manage` |
| `/portfolio/<item_id>/delete` | POST | `portfolio.delete` |
| `/portfolio/<item_id>/edit` | GET, POST | `portfolio.edit` |
| `/portfolio/add` | POST | `portfolio.add` |
| `/portfolio/photo` | POST | `portfolio.photo` |
| `/portfolio/photo/remove` | POST | `portfolio.photo_remove` |
| `/projects/` | GET | `projects.browse` |
| `/projects/<project_id>` | GET | `projects.view` |
| `/register` | GET, POST | `auth.register` |
| `/resume/` | GET | `resume.index` |
| `/resume/compare` | GET, POST | `resume.compare` |
| `/resume/delete` | POST | `resume.delete` |
| `/resume/preview` | GET | `resume.preview` |
| `/resume/recommendations` | GET | `resume.recommendations` |
| `/resume/review` | GET, POST | `resume.review` |
| `/resume/upload` | POST | `resume.upload` |
| `/reviews/` | GET | `reviews.mine` |
| `/reviews/new/<project_id>` | GET, POST | `reviews.new` |
| `/skills/` | GET | `skillgap.index` |
| `/skills/api/demand` | GET | `skillgap.api_demand` |
| `/skills/reports` | GET | `skillgap.reports` |
| `/skills/reports/<report_id>` | GET | `skillgap.report` |
| `/skills/reports/<report_id>/delete` | POST | `skillgap.delete_report` |
| `/skills/save` | POST | `skillgap.save` |
| `/static/<path:filename>` | GET | `static` |
| `/workspace/` | GET | `workspace.index` |
| `/workspace/<project_id>` | GET | `workspace.detail` |
| `/workspace/<project_id>/agreement` | POST | `workspace.agreement` |
| `/workspace/<project_id>/cancel` | POST | `workspace.cancel` |
| `/workspace/<project_id>/complete` | POST | `workspace.complete` |
| `/workspace/<project_id>/milestones` | POST | `workspace.milestone_create` |
| `/workspace/<project_id>/milestones/<milestone_id>/<action>` | POST | `workspace.milestone_action` |
| `/workspace/<project_id>/milestones/<milestone_id>/delete` | POST | `workspace.milestone_delete` |
| `/workspace/<project_id>/milestones/<milestone_id>/edit` | GET, POST | `workspace.milestone_edit` |
| `/workspace/<project_id>/tasks` | POST | `workspace.task_create` |
| `/workspace/<project_id>/tasks/<task_id>/delete` | POST | `workspace.task_delete` |
| `/workspace/<project_id>/tasks/<task_id>/edit` | GET, POST | `workspace.task_edit` |
| `/workspace/<project_id>/tasks/<task_id>/move` | POST | `workspace.task_move` |
