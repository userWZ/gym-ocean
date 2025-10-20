"""
分析objects/目录中每个文件的使用情况
"""

import os
import re


def find_imports(directory, pattern):
    """查找匹配pattern的导入语句"""
    matches = []
    for root, dirs, files in os.walk(directory):
        # 跳过一些目录
        dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git', 'build', 'documents', 'backup']]
        
        for file in files:
            if file.endswith('.py'):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                        if re.search(pattern, content):
                            # 提取具体的导入行
                            lines = content.split('\n')
                            for i, line in enumerate(lines, 1):
                                if re.search(pattern, line):
                                    matches.append((filepath, i, line.strip()))
                except Exception as e:
                    pass
    return matches


def analyze_file_usage(filename, search_patterns):
    """分析单个文件的使用情况"""
    print(f"\n{'='*70}")
    print(f"分析: {filename}")
    print(f"{'='*70}")
    
    total_matches = 0
    for pattern_name, pattern in search_patterns:
        matches = find_imports('.', pattern)
        # 过滤掉自身文件
        matches = [(f, l, c) for f, l, c in matches if filename not in f]
        
        if matches:
            print(f"\n{pattern_name}:")
            for filepath, line_num, line_content in matches:
                # 简化路径显示
                short_path = filepath.replace('./','')
                print(f"  {short_path}:{line_num}")
                print(f"    {line_content}")
            total_matches += len(matches)
    
    if total_matches == 0:
        print("  ❌ 未发现使用（可能可以删除或移动）")
    else:
        print(f"\n  ✅ 总计 {total_matches} 处使用")
    
    return total_matches


def main():
    print("="*70)
    print("Objects/ 目录使用情况分析")
    print("="*70)
    
    files_to_analyze = {
        'auv3d.py': [
            ('导入AUV3D类', r'from objects\.auv3d import|import.*AUV3D'),
            ('使用odesolver45', r'odesolver45'),
        ],
        'current3d.py': [
            ('导入Current类', r'from objects\.current3d import|import.*Current'),
        ],
        'path3d.py': [
            ('导入Path3D类', r'from objects\.path3d import|import.*Path3D'),
        ],
        'obstacle3d.py': [
            ('导入Obstacle类', r'from objects\.obstacle3d import|import.*Obstacle'),
            ('导入MovementPattern', r'MovementPattern'),
        ],
        'QPMI.py': [
            ('导入QPMI', r'from objects\.QPMI import|import.*QPMI'),
            ('使用generate_random_waypoints', r'generate_random_waypoints'),
        ],
        'terrain.py': [
            ('导入terrain', r'from objects\.terrain import|import.*terrain'),
        ],
        'jonswap_wave_current.py': [
            ('导入jonswap', r'from objects\.jonswap|import.*jonswap|import.*JONSWAP'),
        ],
        'usv_usbl.py': [
            ('导入USV或USBL', r'from objects\.usv_usbl import|import.*USV|import.*USBL'),
        ],
    }
    
    results = {}
    for filename, patterns in files_to_analyze.items():
        usage_count = analyze_file_usage(filename, patterns)
        results[filename] = usage_count
    
    # 总结
    print("\n" + "="*70)
    print("总结")
    print("="*70)
    
    print("\n活跃使用（需要保留）:")
    for filename, count in sorted(results.items(), key=lambda x: -x[1]):
        if count > 0:
            print(f"  ✅ {filename}: {count} 处使用")
    
    print("\n未使用或很少使用（可以考虑移除/重构）:")
    for filename, count in sorted(results.items(), key=lambda x: x[1]):
        if count == 0:
            print(f"  ⚠️  {filename}: 未发现使用")
    
    print("\n" + "="*70)
    print("建议")
    print("="*70)
    
    print("\n1. 重复代码（已有新实现）:")
    print("   - auv3d.py → 已被vehicles/auv/替代")
    print("     建议: 添加deprecation警告，保留向后兼容")
    
    print("\n2. 需要迁移到新架构:")
    unused = [f for f, c in results.items() if c > 0 and f != 'auv3d.py']
    for f in unused[:3]:  # 前3个高优先级
        print(f"   - {f}")
    
    print("\n3. 可能可以移除/重组:")
    maybe_remove = [f for f, c in results.items() if c == 0]
    for f in maybe_remove:
        print(f"   - {f}")
    
    print("\n下一步: 查看 documents/OBJECTS_CLEANUP_PLAN.md 获取详细计划")


if __name__ == "__main__":
    main()

