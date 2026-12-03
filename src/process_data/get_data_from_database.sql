-- ==============================================================================
-- 1. 【系统设置】防止超长文本被截断
-- ==============================================================================
SET SESSION group_concat_max_len = 1024 * 1024 * 1024; 

-- ==============================================================================
-- 2. 开始查询
-- ==============================================================================
WITH TargetAdmissions AS (
    -- 【步骤一：筛选目标队列】
    SELECT 
        p.subject_id, 
        adm.hadm_id,
        adm.admission_location, -- [新增] 添加入院地点字段
        p.gender,
        p.anchor_age,
        adm.admittime,
        TRIM(REPLACE(dict.long_title, ', unspecified', '')) AS diagnosis_name
    FROM 
        patients AS p
    JOIN 
        diagnoses_icd AS d ON p.subject_id = d.subject_id AND d.seq_num = 1
    JOIN 
        d_icd_diagnoses AS dict ON d.icd_code = dict.icd_code AND d.icd_version = dict.icd_version
    JOIN
        admissions AS adm ON d.hadm_id = adm.hadm_id
    WHERE 
        p.gender = 'F'
        AND dict.long_title REGEXP 'uterus|uterine|ovar|cervix|cervicitis|vagin|vulv|salping|oophor|adnexa|endometrio|leiomyoma|fibroid|pelvic inflammatory|menstru|menorrhagia|metrorrhagia|amenorrhea|dysmenorrhea|oligomenorrhea|polyp of female|prolapse of female|menopaus|gestational|preeclampsia|eclampsia|placenta|puerperal|ectopic pregnancy|tubal pregnancy|abort|hyperemesis|hydatidiform'
        AND dict.long_title NOT REGEXP 'spine|vertebra|disc|fracture|injury|contusion|dislocation|sprain'
        AND adm.admission_location IN ('EMERGENCY ROOM', 'CLINIC REFERRAL', 'PHYSICIAN REFERRAL')
-- EMERGENCY ROOM; PHYSICIAN REFERRAL; TRANSFER FROM HOSPIT; WALK-IN/SELF REFERRAL; CLINIC REFERRAL; PROCEDURE SITE; AMBULATORY SURGERY;PACU
),

Labs_Agg AS (
    -- 【步骤二：预聚合实验室数据】
    SELECT 
        ta.hadm_id,
        GROUP_CONCAT(
            CONCAT(
                '[', DATE_FORMAT(le.charttime, '%Y-%m-%d %H:%i'), '] ', 
                COALESCE(dl.label, 'Unknown'), ': ', 
                COALESCE(le.valuenum, le.value), ' ', 
                COALESCE(le.valueuom, ''), 
                IF(le.flag IS NOT NULL, CONCAT(' (', le.flag, ')'), '')
            )
            ORDER BY le.charttime ASC
            SEPARATOR '\n'
        ) AS admission_lab_text
    FROM 
        TargetAdmissions ta
    JOIN 
        labevents le ON ta.subject_id = le.subject_id
    LEFT JOIN 
        d_labitems dl ON le.itemid = dl.itemid
    WHERE 
        le.charttime >= DATE_SUB(ta.admittime, INTERVAL 24 HOUR)
        AND le.charttime <= ta.admittime
    GROUP BY 
        ta.hadm_id
),

Rads_Agg AS (
    -- 【步骤三：预聚合放射科报告】
    SELECT 
        ta.hadm_id,
        GROUP_CONCAT(
            CONCAT(
                rad.text
            )
            ORDER BY rad.charttime ASC
            SEPARATOR '\n\n~~~ NEXT RAD REPORT ~~~\n\n'
        ) AS admission_rad_text
    FROM 
        TargetAdmissions ta
    JOIN 
        radiology rad ON ta.hadm_id = rad.hadm_id
    WHERE 
        rad.charttime >= DATE_SUB(ta.admittime, INTERVAL 24 HOUR)
        AND rad.charttime <= ta.admittime
    GROUP BY 
        ta.hadm_id
),

Notes_Agg AS (
    -- 【步骤四：预聚合出院小结】
    SELECT 
        ta.hadm_id,
        GROUP_CONCAT(
            CONCAT(
                'Note ID: ', ds.note_id, '\n',
                '--------------------------------------------------\n',
                ds.text
            )
            ORDER BY ds.charttime ASC
            SEPARATOR '\n\n~~~ NEXT NOTE ~~~\n\n'
        ) AS admission_note_text
    FROM 
        TargetAdmissions ta
    JOIN 
        discharge ds ON ta.hadm_id = ds.hadm_id
    GROUP BY 
        ta.hadm_id
)

-- ==============================================================================
-- 3. 最终汇总 (以 HADM_ID 为主键，增加过滤条件)
-- ==============================================================================
SELECT 
    ta.subject_id,
    ta.hadm_id,
    ta.admission_location, -- [新增] 在最终结果中显示入院地点
    ta.admittime,
    ta.gender,
    ta.anchor_age,
    ta.diagnosis_name,
    
    -- 1. 实验室数据 (如为空则显示提示，但不会被筛选逻辑遗漏，因为筛选逻辑在 WHERE)
    COALESCE(l.admission_lab_text, 'None') AS labs_24h_prior,
    
    -- 2. 影像报告
    COALESCE(r.admission_rad_text, 'None') AS radiology_24h_prior,
    
    -- 3. 出院小结
    n.admission_note_text AS discharge_summary

FROM 
    TargetAdmissions ta
LEFT JOIN 
    Labs_Agg l ON ta.hadm_id = l.hadm_id
LEFT JOIN 
    Rads_Agg r ON ta.hadm_id = r.hadm_id
LEFT JOIN 
    Notes_Agg n ON ta.hadm_id = n.hadm_id

WHERE 
    -- 【条件 1】出院小结必须存在 (不为空)
    n.admission_note_text IS NOT NULL
    
    -- 【条件 2】实验室数据 和 放射科数据 不能同时为空
    -- 也就是说：(有实验室数据) 或者 (有影像数据) 至少满足其一
    AND (l.admission_lab_text IS NOT NULL OR r.admission_rad_text IS NOT NULL)

ORDER BY 
    ta.subject_id, ta.admittime;