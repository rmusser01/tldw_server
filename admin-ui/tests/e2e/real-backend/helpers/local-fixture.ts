import { execFile } from 'node:child_process';
import { delimiter, resolve } from 'node:path';
import { promisify } from 'node:util';

import { buildBackendEnv, getPythonCommand } from './backend-lifecycle';
import { shouldManageBackend, type RealBackendProjectEnv } from './project-env';

export async function runFixture(
  project: RealBackendProjectEnv, script: 'organization_role.py' | 'jobs_maintenance.py', ...args: string[]
): Promise<string> {
  if (!shouldManageBackend(project.projectName)) throw new Error('Expected a managed backend');
  const cwd = resolve('..');
  const env = buildBackendEnv(project, { ADMIN_E2E_TEMP_ROOT: '/tmp' });
  env.PYTHONPATH = [cwd, env.PYTHONPATH].filter(Boolean).join(delimiter);
  const { stdout } = await promisify(execFile)(getPythonCommand(), [
    resolve('tests/e2e/real-backend/helpers', script), ...args,
  ], { cwd, env });
  return stdout;
}
