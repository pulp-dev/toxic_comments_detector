from psycopg.types.json import Jsonb

from src.training.evaluate import decide_promotion


def publish_candidate(registry, artifacts, run_id, base, staged, manifest, baseline, candidate, config):
    version = manifest['version']
    approved, reason = decide_promotion(candidate, baseline, config)
    if not approved:
        registry.finish_run(run_id, 'rejected', reason)
        return
    destination = artifacts.versions / version
    if not destination.exists():
        staged.rename(destination)
    actual = artifacts._inspect(destination)
    if actual != manifest:
        raise ValueError('Артефакт кандидата изменился')
    with registry.connect() as db:
        db.execute('UPDATE model_versions SET artifact_path = %s WHERE version = %s', (str(destination), version))
    registry.publish(run_id, base, destination, manifest)
    artifacts._point_to(version)


def register_candidate(registry, run_id, base, staged, manifest):
    with registry.connect() as db:
        db.execute('UPDATE training_runs SET candidate_version = %s WHERE run_id = %s', (manifest['version'], run_id))
        db.execute('INSERT INTO model_versions (version, parent_version, artifact_path, manifest, run_id) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (version) DO UPDATE SET artifact_path = EXCLUDED.artifact_path, manifest = EXCLUDED.manifest',
                   (manifest['version'], base, str(staged), Jsonb(manifest), run_id))
