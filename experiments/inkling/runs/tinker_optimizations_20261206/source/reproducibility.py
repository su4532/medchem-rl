"""Measure within-method server variation after restoring identical state."""
import asyncio
import json

import benchmark as bench


async def main():
    original=bench.ROOT
    plan=bench.read(original/'plan.json')
    root=original/'reproducibility'
    root.mkdir(exist_ok=True)
    for name in ['private','initial-adapter']:
        target=root/name
        if not target.exists():target.symlink_to(original/name,target_is_directory=True)
    bench.ROOT=root
    comparisons=[]
    for arm in ['callback','native_serial']:
        current=await bench.numeric_arm(plan,'real',arm)
        previous=bench.read(original/'numerical/real'/arm/'summary.json')
        adapters=bench.compare_adapter(original/'numerical/real'/arm/'adapter/adapter_model.safetensors',
                                      root/'numerical/real'/arm/'adapter/adapter_model.safetensors',
                                      original/'initial-adapter/adapter_model.safetensors')
        a=previous['unclipped_grad_norm'];b=current['unclipped_grad_norm']
        comparisons.append(dict(arm=arm,first_norm=a,repeated_norm=b,gradient_norm_relative_error=abs(a-b)/abs(a),adapter=adapters))
        bench.save(root/'report.json',dict(comparisons=comparisons,scope='Same method, saved data, weights and optimizer state; characterizes live-server repeatability without relaxing the predeclared migration tolerances.'))
    print(json.dumps(comparisons),flush=True)


if __name__=='__main__':asyncio.run(main())
